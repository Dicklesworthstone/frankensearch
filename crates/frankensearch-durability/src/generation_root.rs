//! Pure route validation and portable descriptor-relative admission for
//! capability-based generation roots.
//!
//! This module deliberately separates route syntax from filesystem admission.
//! The descriptor-relative traversal and immutable generation publication layer
//! only accepts a [`GenerationRootRouteV1`] produced here and operates strictly
//! relative to a caller-supplied directory descriptor, so it never reinterprets
//! ambient, absolute, or traversal-bearing paths.
//!
//! Supported hosted platforms:
//! - Linux (`target_os = "linux"`): `openat`/`fstat`/`fstatfs`/`fstatvfs` with
//!   `O_NOATIME`, `O_NOFOLLOW`, `O_CLOEXEC`, `O_DIRECTORY`, and same-device
//!   checks.
//! - macOS (`target_os = "macos"`): `openat`/`fstat`/`fstatfs` with
//!   `O_NOFOLLOW`, `O_CLOEXEC`, `O_DIRECTORY`, mount-policy verification, and
//!   same-device/same-inode checks.
//! - Other targets: fail closed with
//!   [`GenerationRootAdmissionErrorV1::UnsupportedPlatform`] and zero I/O.

use std::ffi::{OsStr, OsString};
use std::fmt;
use std::fs::File;
#[cfg(any(target_os = "linux", target_os = "macos"))]
use std::io::{Read as _, Write as _};
use std::path::{Component, Path};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

/// Bounded reason why a generation-root route cannot enter capability-based
/// filesystem traversal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GenerationRootRouteErrorV1 {
    /// The route has no component.
    Empty,
    /// The route contains a separator, dot component, parent component, or
    /// platform prefix that would make its interpretation non-canonical.
    UnsafeComponent,
    /// The route contains an embedded NUL byte.
    NulByte,
}

impl fmt::Display for GenerationRootRouteErrorV1 {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let message = match self {
            Self::Empty => "generation-root route is empty",
            Self::UnsafeComponent => "generation-root route has an unsafe component",
            Self::NulByte => "generation-root route contains a NUL byte",
        };
        formatter.write_str(message)
    }
}

impl std::error::Error for GenerationRootRouteErrorV1 {}

/// Bounded reason why a trusted generation-root descriptor cannot admit a
/// descendant directory, immutable file, or generation publication.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GenerationRootAdmissionErrorV1 {
    /// The supplied descriptor is not a directory.
    NotDirectory,
    /// A descendant crosses the trusted root's device boundary.
    CrossDevice,
    /// A candidate is not a single-link regular file.
    UnsafeFileType,
    /// A file owner does not match the caller's explicit policy.
    OwnerMismatch,
    /// A file mode does not match the caller's explicit policy.
    ModeMismatch,
    /// A file exceeded the caller's bounded read ceiling.
    FileTooLarge,
    /// Identity metadata changed while the root or file was being retained.
    IdentityChanged,
    /// The platform does not yet provide the required descriptor admission.
    UnsupportedPlatform,
    /// The backing mount does not satisfy the caller's durability mount policy.
    UnsupportedMountPolicy,
    /// Attempted to retire or overwrite the active generation or an existing
    /// immutable generation.
    ActiveGeneration,
    /// The active pointer, authority manifest, or payload checksum failed
    /// verification.
    CorruptGeneration,
    /// No active generation or named generation exists under the root.
    NotFound,
    /// A descriptor operation failed without exposing path text.
    Io,
}

impl fmt::Display for GenerationRootAdmissionErrorV1 {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let message = match self {
            Self::NotDirectory => "generation-root descriptor is not a directory",
            Self::CrossDevice => "generation-root descendant crosses a device boundary",
            Self::UnsafeFileType => "generation-root candidate is not a safe regular file",
            Self::OwnerMismatch => "generation-root file owner does not match policy",
            Self::ModeMismatch => "generation-root file mode does not match policy",
            Self::FileTooLarge => "generation-root file exceeds the bounded read ceiling",
            Self::IdentityChanged => "generation-root identity changed during admission",
            Self::UnsupportedPlatform => "generation-root descriptor admission is unsupported",
            Self::UnsupportedMountPolicy => {
                "generation-root backing mount does not satisfy durability policy"
            }
            Self::ActiveGeneration => {
                "generation-root refused to mutate or retire an active or immutable generation"
            }
            Self::CorruptGeneration => {
                "generation-root authority metadata or payload checksum is corrupt"
            }
            Self::NotFound => "generation-root generation or active pointer was not found",
            Self::Io => "generation-root descriptor operation failed",
        };
        formatter.write_str(message)
    }
}

impl std::error::Error for GenerationRootAdmissionErrorV1 {}

/// Broad filesystem mount classification bound to a trusted directory
/// descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GenerationRootMountKindV1 {
    /// Local block-backed filesystem (`ext4`, `xfs`, `btrfs`, `apfs`, `hfs`, etc.).
    Local,
    /// In-memory filesystem (`tmpfs`, `ramfs`).
    Memory,
    /// Network or FUSE-backed filesystem (`nfs`, `cifs`, `smbfs`, `fuse`, etc.).
    Network,
    /// Virtual or pseudo filesystem (`proc`, `sysfs`, `devfs`, `autofs`, etc.).
    Virtual,
    /// Unrecognized filesystem type.
    Unknown,
}

/// Mount metadata captured directly from an open directory descriptor via
/// `fstatfs`/`fstatvfs`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenerationRootMountInfoV1 {
    /// Canonical lowercase filesystem type name (e.g. `"ext4"`, `"apfs"`, `"tmpfs"`).
    pub fstype: String,
    /// Classified durability category.
    pub kind: GenerationRootMountKindV1,
    /// Whether the mount is read-only.
    pub read_only: bool,
    /// Whether the mount suppresses access-time updates (`ST_NOATIME`/`MNT_NOATIME`).
    pub noatime: bool,
    /// Host OS family that produced this admission (`"linux"` or `"macos"`).
    pub platform: &'static str,
}

/// Explicit mount admission policy enforced on root admission and generation
/// publication.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct GenerationRootMountPolicyV1 {
    /// Whether local disk mounts are admitted.
    pub allow_local_mounts: bool,
    /// Whether in-memory mounts (`tmpfs`/`ramfs`) are admitted.
    pub allow_memory_mounts: bool,
    /// Whether network/FUSE mounts are admitted.
    pub allow_network_mounts: bool,
    /// Whether virtual/pseudo mounts are admitted.
    pub allow_virtual_mounts: bool,
    /// Whether read-only mounts are admitted (publication always refuses
    /// read-only mounts regardless of this flag).
    pub allow_read_only_mounts: bool,
}

impl GenerationRootMountPolicyV1 {
    /// Standard durability policy: allows local and in-memory writable mounts,
    /// and refuses network, virtual, unknown, and read-only mounts.
    #[must_use]
    pub const fn standard() -> Self {
        Self {
            allow_local_mounts: true,
            allow_memory_mounts: true,
            allow_network_mounts: false,
            allow_virtual_mounts: false,
            allow_read_only_mounts: false,
        }
    }

    /// Strict local-disk durability policy: admits only writable local
    /// filesystems and rejects `tmpfs`/memory, network, virtual, and read-only
    /// mounts.
    #[must_use]
    pub const fn strict_local_only() -> Self {
        Self {
            allow_local_mounts: true,
            allow_memory_mounts: false,
            allow_network_mounts: false,
            allow_virtual_mounts: false,
            allow_read_only_mounts: false,
        }
    }

    /// Check whether `mount` satisfies this policy (optionally requiring a
    /// writable mount for publication).
    pub fn check(
        &self,
        mount: &GenerationRootMountInfoV1,
        require_writable: bool,
    ) -> Result<(), GenerationRootAdmissionErrorV1> {
        if mount.read_only && (require_writable || !self.allow_read_only_mounts) {
            return Err(GenerationRootAdmissionErrorV1::UnsupportedMountPolicy);
        }
        let kind_allowed = match mount.kind {
            GenerationRootMountKindV1::Local => self.allow_local_mounts,
            GenerationRootMountKindV1::Memory => self.allow_memory_mounts,
            GenerationRootMountKindV1::Network => self.allow_network_mounts,
            GenerationRootMountKindV1::Virtual => self.allow_virtual_mounts,
            GenerationRootMountKindV1::Unknown => false,
        };
        if !kind_allowed {
            return Err(GenerationRootAdmissionErrorV1::UnsupportedMountPolicy);
        }
        Ok(())
    }
}

/// One canonical relative route to be resolved from an already trusted
/// directory descriptor.
///
/// The type owns only normal path components. It does not touch the
/// filesystem, follow symlinks, consult the current directory, or normalize a
/// caller-controlled route. Those operations are deferred to the
/// descriptor-relative admission layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenerationRootRouteV1 {
    components: Vec<OsString>,
}

impl GenerationRootRouteV1 {
    /// Parse one canonical, non-empty relative route.
    ///
    /// # Errors
    ///
    /// Returns a bounded error for every ambiguous route shape before any
    /// filesystem operation can occur.
    pub fn parse(route: &Path) -> Result<Self, GenerationRootRouteErrorV1> {
        #[cfg(unix)]
        validate_unix_route_bytes(route.as_os_str())?;

        let mut components = Vec::new();
        for component in route.components() {
            match component {
                Component::Normal(component) => components.push(component.to_owned()),
                Component::CurDir
                | Component::ParentDir
                | Component::RootDir
                | Component::Prefix(_) => return Err(GenerationRootRouteErrorV1::UnsafeComponent),
            }
        }
        if components.is_empty() {
            return Err(GenerationRootRouteErrorV1::Empty);
        }
        Ok(Self { components })
    }

    /// Construct a route containing exactly one normal component.
    ///
    /// # Errors
    ///
    /// Returns the same bounded validation error as [`Self::parse`].
    pub fn from_component(component: &OsStr) -> Result<Self, GenerationRootRouteErrorV1> {
        let route = Self::parse(Path::new(component))?;
        if route.components.len() != 1 {
            return Err(GenerationRootRouteErrorV1::UnsafeComponent);
        }
        Ok(route)
    }

    /// Components to resolve in order from an explicit trusted descriptor.
    #[must_use]
    pub fn components(&self) -> &[OsString] {
        &self.components
    }
}

/// Explicit immutable-file policy supplied by the generation-root owner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GenerationRootFilePolicyV1 {
    /// Required Unix owner identity.
    pub expected_uid: u32,
    /// Required permission bits, excluding the file-type bits.
    pub expected_mode: u32,
    /// Maximum exact byte count admitted into retained memory.
    pub max_bytes: u64,
}

/// Explicit ownership and permission policy for the trusted root descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GenerationRootDirectoryPolicyV1 {
    /// Required Unix owner identity.
    pub expected_uid: u32,
    /// Required permission bits, excluding the directory type bits.
    pub expected_mode: u32,
}

/// Explicit policy governing immutable generation publication under a trusted
/// generation root.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GenerationPublicationPolicyV1 {
    /// Ownership, permission, and maximum byte policy for published files.
    pub file_policy: GenerationRootFilePolicyV1,
    /// Mount policy that must hold before any publication byte is written or a
    /// receipt is emitted.
    pub mount_policy: GenerationRootMountPolicyV1,
    /// Whether to `fsync` staged files, directories, and the activation pointer.
    pub require_durable_sync: bool,
}

/// Stable descriptor witness captured before and after a bounded file read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GenerationRootFileWitnessV1 {
    /// Owning filesystem device number.
    pub device: u64,
    /// Inode number bound to the retained descriptor.
    pub inode: u64,
    /// Full raw mode captured from the descriptor.
    pub mode: u32,
    /// Link count captured from the descriptor.
    pub links: u64,
    /// Owner identity captured from the descriptor.
    pub uid: u32,
    /// Group identity captured from the descriptor.
    pub gid: u32,
    /// Exact retained length.
    pub size: u64,
    /// Modification timestamp seconds and nanoseconds.
    pub mtime: (i64, u64),
    /// Status-change timestamp seconds and nanoseconds.
    pub ctime: (i64, u64),
    /// Last-access timestamp seconds and nanoseconds.
    ///
    /// On Linux (`O_NOATIME`) and `MNT_NOATIME` macOS mounts this is part of
    /// the strict before/after mutation witness. On macOS mounts without
    /// `MNT_NOATIME`, the exact observed timestamp is still recorded while the
    /// before/after check verifies all structural fields (`device`, `inode`,
    /// `mode`, `links`, `uid`, `gid`, `size`, `mtime`, `ctime`).
    pub atime: (i64, u64),
}

/// A descriptor-retained, byte-exact immutable file admitted below a trusted
/// generation-root capability.
#[derive(Debug)]
pub struct RetainedGenerationRootFileV1 {
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    descriptor: File,
    bytes: Arc<[u8]>,
    witness: GenerationRootFileWitnessV1,
}

impl RetainedGenerationRootFileV1 {
    /// Immutable bytes read from the retained descriptor.
    #[must_use]
    pub fn bytes(&self) -> &Arc<[u8]> {
        &self.bytes
    }

    /// Stable descriptor witness validated before and after the read.
    #[must_use]
    pub const fn witness(&self) -> GenerationRootFileWitnessV1 {
        self.witness
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
impl std::os::fd::AsFd for RetainedGenerationRootFileV1 {
    fn as_fd(&self) -> std::os::fd::BorrowedFd<'_> {
        std::os::fd::AsFd::as_fd(&self.descriptor)
    }
}

/// Durability receipt returned only after a generation is staged, verified,
/// atomically activated, synced, and reopened through the trusted root
/// descriptor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenerationReceiptV1 {
    /// Published generation identifier.
    pub generation_id: String,
    /// Trusted root device identity verified before and after activation.
    pub root_device: u64,
    /// Trusted root inode identity verified before and after activation.
    pub root_inode: u64,
    /// Retained witness of the generation's `AUTHORITY` manifest.
    pub authority_witness: GenerationRootFileWitnessV1,
    /// Retained witness of the generation's immutable `PAYLOAD`.
    pub payload_witness: GenerationRootFileWitnessV1,
    /// CRC32 checksum verified over the reopened immutable payload bytes.
    pub payload_crc32: u32,
    /// Backing mount filesystem type name verified during publication.
    pub mount_fstype: String,
    /// Platform that executed the verified publication (`"linux"` or `"macos"`).
    pub platform: &'static str,
}

/// An active immutable generation reopened and checksum-verified strictly
/// through a trusted root descriptor.
#[derive(Debug)]
pub struct OpenedGenerationV1 {
    /// Active generation identifier.
    pub generation_id: String,
    /// Trusted root device identity at open time.
    pub root_device: u64,
    /// Trusted root inode identity at open time.
    pub root_inode: u64,
    /// Descriptor-retained `AUTHORITY` manifest.
    pub authority: RetainedGenerationRootFileV1,
    /// Descriptor-retained immutable `PAYLOAD`.
    pub payload: RetainedGenerationRootFileV1,
    /// Verified CRC32 checksum of `payload`.
    pub payload_crc32: u32,
}

/// Summary produced by [`GenerationRootCapabilityV1::recover_active_generation`].
#[derive(Debug)]
pub struct GenerationRecoveryReportV1 {
    /// Verified active generation, if one had reached activation.
    pub active: Option<OpenedGenerationV1>,
    /// Incomplete `.staging-*` directories removed via descriptor-relative
    /// cleanup.
    pub removed_staging_dirs: Vec<String>,
    /// Whether an orphaned `.CURRENT.tmp` pointer file was cleaned up.
    pub removed_temp_pointer: bool,
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
const GENERATIONS_DIR: &str = "generations";
#[cfg(any(target_os = "linux", target_os = "macos"))]
const CURRENT_POINTER_FILE: &str = "CURRENT";
#[cfg(any(target_os = "linux", target_os = "macos"))]
const CURRENT_POINTER_TMP: &str = ".CURRENT.tmp";
#[cfg(any(target_os = "linux", target_os = "macos"))]
const AUTHORITY_FILE: &str = "AUTHORITY";
#[cfg(any(target_os = "linux", target_os = "macos"))]
const PAYLOAD_FILE: &str = "PAYLOAD";
#[cfg(any(target_os = "linux", target_os = "macos"))]
const STAGING_PREFIX: &str = ".staging-";
#[cfg(any(target_os = "linux", target_os = "macos"))]
const METADATA_MAX_BYTES: u64 = 16 * 1024;
#[cfg(any(target_os = "linux", target_os = "macos"))]
const S_IFMT_MASK: u32 = 0o170_000;
#[cfg(any(target_os = "linux", target_os = "macos"))]
const S_IFREG_BITS: u32 = 0o100_000;

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[derive(Debug, Serialize, Deserialize)]
struct GenerationAuthorityDocV1 {
    version: u32,
    generation_id: String,
    payload_size: u64,
    payload_crc32: u32,
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[derive(Debug, Serialize, Deserialize)]
struct CurrentPointerDocV1 {
    version: u32,
    active_generation: String,
    payload_size: u64,
    payload_crc32: u32,
}

/// A caller-provided directory capability with no ambient path fallback.
#[derive(Debug)]
pub struct GenerationRootCapabilityV1 {
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    directory: File,
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    device: u64,
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    inode: u64,
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    directory_policy: GenerationRootDirectoryPolicyV1,
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    mount_info: GenerationRootMountInfoV1,
}

impl GenerationRootCapabilityV1 {
    /// Admit an explicit directory descriptor as a trusted generation root.
    ///
    /// # Errors
    ///
    /// Supported Unix targets (Linux and macOS) validate descriptor type,
    /// ownership, mode, link state, and mount metadata. Other targets
    /// intentionally return a typed zero-I/O unsupported result until their
    /// platform qualification is implemented.
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    pub fn from_trusted_directory(
        directory: File,
        policy: GenerationRootDirectoryPolicyV1,
    ) -> Result<Self, GenerationRootAdmissionErrorV1> {
        let stat = rustix::fs::fstat(&directory).map_err(|_| GenerationRootAdmissionErrorV1::Io)?;
        if rustix::fs::FileType::from_raw_mode(stat.st_mode) != rustix::fs::FileType::Directory {
            return Err(GenerationRootAdmissionErrorV1::NotDirectory);
        }
        if widen_u64(stat.st_nlink) == 0 {
            return Err(GenerationRootAdmissionErrorV1::IdentityChanged);
        }
        if stat.st_uid != policy.expected_uid {
            return Err(GenerationRootAdmissionErrorV1::OwnerMismatch);
        }
        if widen_mode(stat.st_mode) & 0o7777 != policy.expected_mode {
            return Err(GenerationRootAdmissionErrorV1::ModeMismatch);
        }
        let mount_info = inspect_directory_mount(&directory)?;
        Ok(Self {
            directory,
            device: dev_to_u64(stat.st_dev),
            inode: widen_u64(stat.st_ino),
            directory_policy: policy,
            mount_info,
        })
    }

    /// Typed zero-I/O stub for unsupported qualification targets.
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    pub fn from_trusted_directory(
        directory: File,
        policy: GenerationRootDirectoryPolicyV1,
    ) -> Result<Self, GenerationRootAdmissionErrorV1> {
        drop(directory);
        let _ = policy;
        Err(GenerationRootAdmissionErrorV1::UnsupportedPlatform)
    }

    /// Admit an explicit directory descriptor while enforcing a durability
    /// mount policy up front.
    ///
    /// # Errors
    ///
    /// Returns [`GenerationRootAdmissionErrorV1::UnsupportedMountPolicy`] if
    /// the backing mount does not satisfy `mount_policy`, or
    /// [`GenerationRootAdmissionErrorV1::UnsupportedPlatform`] on unsupported
    /// targets.
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    pub fn from_trusted_directory_with_mount_policy(
        directory: File,
        policy: GenerationRootDirectoryPolicyV1,
        mount_policy: GenerationRootMountPolicyV1,
    ) -> Result<Self, GenerationRootAdmissionErrorV1> {
        let root = Self::from_trusted_directory(directory, policy)?;
        mount_policy.check(&root.mount_info, false)?;
        Ok(root)
    }

    /// Typed zero-I/O stub for unsupported qualification targets.
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    pub fn from_trusted_directory_with_mount_policy(
        directory: File,
        policy: GenerationRootDirectoryPolicyV1,
        mount_policy: GenerationRootMountPolicyV1,
    ) -> Result<Self, GenerationRootAdmissionErrorV1> {
        drop(directory);
        let _ = (policy, mount_policy);
        Err(GenerationRootAdmissionErrorV1::UnsupportedPlatform)
    }

    /// Device identity bound to this trusted root descriptor.
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[must_use]
    pub const fn device(&self) -> u64 {
        self.device
    }

    /// Inode identity bound to this trusted root descriptor.
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[must_use]
    pub const fn inode(&self) -> u64 {
        self.inode
    }

    /// Mount metadata bound to this trusted root descriptor.
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[must_use]
    pub const fn mount_info(&self) -> &GenerationRootMountInfoV1 {
        &self.mount_info
    }

    /// Re-verify that the retained directory descriptor still matches its
    /// admitted device, inode, link state, owner, mode, and mount identity.
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    pub fn verify_root_identity(&self) -> Result<(), GenerationRootAdmissionErrorV1> {
        let stat =
            rustix::fs::fstat(&self.directory).map_err(|_| GenerationRootAdmissionErrorV1::Io)?;
        if rustix::fs::FileType::from_raw_mode(stat.st_mode) != rustix::fs::FileType::Directory {
            return Err(GenerationRootAdmissionErrorV1::NotDirectory);
        }
        if dev_to_u64(stat.st_dev) != self.device {
            return Err(GenerationRootAdmissionErrorV1::CrossDevice);
        }
        if widen_u64(stat.st_ino) != self.inode || widen_u64(stat.st_nlink) == 0 {
            return Err(GenerationRootAdmissionErrorV1::IdentityChanged);
        }
        if stat.st_uid != self.directory_policy.expected_uid {
            return Err(GenerationRootAdmissionErrorV1::OwnerMismatch);
        }
        if widen_mode(stat.st_mode) & 0o7777 != self.directory_policy.expected_mode {
            return Err(GenerationRootAdmissionErrorV1::ModeMismatch);
        }
        let current_mount = inspect_directory_mount(&self.directory)?;
        if current_mount.fstype != self.mount_info.fstype
            || current_mount.kind != self.mount_info.kind
            || current_mount.read_only != self.mount_info.read_only
        {
            return Err(GenerationRootAdmissionErrorV1::IdentityChanged);
        }
        #[cfg(target_os = "macos")]
        {
            // APFS keeps `st_nlink >= 2` on an open unlinked directory; probing
            // the descriptor's own parent entry detects an unlinked root vnode
            // without any ambient path resolution.
            if let Err(rustix::io::Errno::NOENT | rustix::io::Errno::STALE) =
                rustix::fs::statat(&self.directory, "..", rustix::fs::AtFlags::SYMLINK_NOFOLLOW)
            {
                return Err(GenerationRootAdmissionErrorV1::IdentityChanged);
            }
        }
        Ok(())
    }

    /// Resolve one canonical relative route from the retained root descriptor.
    ///
    /// # Errors
    ///
    /// Rejects symlink/non-directory traversal, root identity drift, and
    /// nested-device or mount-policy crossings.
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    pub fn descend(
        &self,
        route: &GenerationRootRouteV1,
    ) -> Result<Self, GenerationRootAdmissionErrorV1> {
        self.verify_root_identity()?;
        let mut current = self
            .directory
            .try_clone()
            .map_err(|_| GenerationRootAdmissionErrorV1::Io)?;
        let mut current_inode = self.inode;
        for component in route.components() {
            let descriptor = rustix::fs::openat(
                &current,
                component,
                rustix::fs::OFlags::RDONLY
                    | rustix::fs::OFlags::CLOEXEC
                    | rustix::fs::OFlags::NOFOLLOW
                    | rustix::fs::OFlags::DIRECTORY
                    | rustix::fs::OFlags::NONBLOCK,
                rustix::fs::Mode::empty(),
            )
            .map_err(|error| match error {
                rustix::io::Errno::LOOP | rustix::io::Errno::NOTDIR => {
                    GenerationRootAdmissionErrorV1::NotDirectory
                }
                rustix::io::Errno::NOENT => GenerationRootAdmissionErrorV1::NotFound,
                _ => GenerationRootAdmissionErrorV1::Io,
            })?;
            let stat =
                rustix::fs::fstat(&descriptor).map_err(|_| GenerationRootAdmissionErrorV1::Io)?;
            if rustix::fs::FileType::from_raw_mode(stat.st_mode) != rustix::fs::FileType::Directory
            {
                return Err(GenerationRootAdmissionErrorV1::NotDirectory);
            }
            if dev_to_u64(stat.st_dev) != self.device {
                return Err(GenerationRootAdmissionErrorV1::CrossDevice);
            }
            if widen_u64(stat.st_nlink) == 0 {
                return Err(GenerationRootAdmissionErrorV1::IdentityChanged);
            }
            if stat.st_uid != self.directory_policy.expected_uid {
                return Err(GenerationRootAdmissionErrorV1::OwnerMismatch);
            }
            if widen_mode(stat.st_mode) & 0o7777 != self.directory_policy.expected_mode {
                return Err(GenerationRootAdmissionErrorV1::ModeMismatch);
            }
            let file = File::from(descriptor);
            let child_mount = inspect_directory_mount(&file)?;
            if child_mount.fstype != self.mount_info.fstype
                || child_mount.kind != self.mount_info.kind
            {
                return Err(GenerationRootAdmissionErrorV1::CrossDevice);
            }
            current_inode = widen_u64(stat.st_ino);
            current = file;
        }
        Ok(Self {
            directory: current,
            device: self.device,
            inode: current_inode,
            directory_policy: self.directory_policy,
            mount_info: self.mount_info.clone(),
        })
    }

    /// Typed stub for unsupported qualification targets.
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    pub fn descend(
        &self,
        route: &GenerationRootRouteV1,
    ) -> Result<Self, GenerationRootAdmissionErrorV1> {
        let _ = route;
        Err(GenerationRootAdmissionErrorV1::UnsupportedPlatform)
    }

    /// Read and retain an immutable single-link regular file below this root.
    ///
    /// # Errors
    ///
    /// Rejects symlinks, special files, policy mismatch, excessive allocation,
    /// and descriptor identity changes without reopening by pathname.
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    pub fn read_regular_file(
        &self,
        name: &OsStr,
        policy: GenerationRootFilePolicyV1,
    ) -> Result<RetainedGenerationRootFileV1, GenerationRootAdmissionErrorV1> {
        self.verify_root_identity()?;
        let route = GenerationRootRouteV1::from_component(name)
            .map_err(|_| GenerationRootAdmissionErrorV1::Io)?;
        let component = route
            .components()
            .first()
            .ok_or(GenerationRootAdmissionErrorV1::Io)?;
        let base_flags = rustix::fs::OFlags::RDONLY
            | rustix::fs::OFlags::CLOEXEC
            | rustix::fs::OFlags::NOFOLLOW
            | rustix::fs::OFlags::NONBLOCK;
        #[cfg(target_os = "linux")]
        let flags = base_flags | rustix::fs::OFlags::from_bits_retain(libc::O_NOATIME as u32);
        #[cfg(target_os = "macos")]
        let flags = base_flags;
        let descriptor =
            rustix::fs::openat(&self.directory, component, flags, rustix::fs::Mode::empty())
                .map_err(|error| match error {
                    rustix::io::Errno::LOOP | rustix::io::Errno::NOTDIR => {
                        GenerationRootAdmissionErrorV1::UnsafeFileType
                    }
                    rustix::io::Errno::NOENT => GenerationRootAdmissionErrorV1::NotFound,
                    _ => GenerationRootAdmissionErrorV1::Io,
                })?;
        let mut file = File::from(descriptor);
        let before = file_witness(&file)?;
        validate_file_policy(before, self.device, policy)?;
        let capacity = usize::try_from(before.size)
            .map_err(|_| GenerationRootAdmissionErrorV1::FileTooLarge)?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(capacity)
            .map_err(|_| GenerationRootAdmissionErrorV1::FileTooLarge)?;
        std::io::Read::by_ref(&mut file)
            .take(policy.max_bytes.saturating_add(1))
            .read_to_end(&mut bytes)
            .map_err(|_| GenerationRootAdmissionErrorV1::Io)?;
        if u64::try_from(bytes.len()).map_err(|_| GenerationRootAdmissionErrorV1::FileTooLarge)?
            != before.size
        {
            return Err(GenerationRootAdmissionErrorV1::IdentityChanged);
        }
        let after = file_witness(&file)?;
        let enforce_atime = cfg!(target_os = "linux") || self.mount_info.noatime;
        if !witnesses_consistent(before, after, enforce_atime) {
            return Err(GenerationRootAdmissionErrorV1::IdentityChanged);
        }
        Ok(RetainedGenerationRootFileV1 {
            descriptor: file,
            bytes: Arc::from(bytes),
            witness: after,
        })
    }

    /// Typed stub for unsupported qualification targets.
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    pub fn read_regular_file(
        &self,
        name: &OsStr,
        policy: GenerationRootFilePolicyV1,
    ) -> Result<RetainedGenerationRootFileV1, GenerationRootAdmissionErrorV1> {
        let _ = (name, policy);
        Err(GenerationRootAdmissionErrorV1::UnsupportedPlatform)
    }

    /// Stage, sync, atomically activate, and verify a new immutable generation
    /// strictly relative to this trusted directory descriptor.
    ///
    /// # Errors
    ///
    /// Fails closed before mutating disk if root identity drifted, the backing
    /// mount violates `policy.mount_policy`, `generation_id` is invalid or
    /// already exists, or payload exceeds `policy.file_policy.max_bytes`.
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    pub fn publish_generation(
        &self,
        generation_id: &str,
        payload: &[u8],
        policy: GenerationPublicationPolicyV1,
    ) -> Result<GenerationReceiptV1, GenerationRootAdmissionErrorV1> {
        validate_generation_id(generation_id)?;
        let payload_len = u64::try_from(payload.len())
            .map_err(|_| GenerationRootAdmissionErrorV1::FileTooLarge)?;
        if payload_len > policy.file_policy.max_bytes {
            return Err(GenerationRootAdmissionErrorV1::FileTooLarge);
        }
        self.verify_root_identity()?;
        policy.mount_policy.check(&self.mount_info, true)?;

        let generations_dir = self.ensure_generations_dir(policy.require_durable_sync)?;
        if self.generation_exists_in(&generations_dir, generation_id)? {
            return Err(GenerationRootAdmissionErrorV1::ActiveGeneration);
        }

        let staging_name = format!("{STAGING_PREFIX}{generation_id}");
        let dir_mode = mode_from_u32(self.directory_policy.expected_mode);
        let file_mode = mode_from_u32(policy.file_policy.expected_mode);
        let payload_crc32 = crc32fast::hash(payload);

        // Stage into `.staging-<generation_id>` so crashes before activation
        // leave the prior active generation untouched.
        rustix::fs::mkdirat(&generations_dir.directory, &staging_name, dir_mode).map_err(
            |error| match error {
                rustix::io::Errno::EXIST => GenerationRootAdmissionErrorV1::ActiveGeneration,
                _ => GenerationRootAdmissionErrorV1::Io,
            },
        )?;
        let staging_route = GenerationRootRouteV1::from_component(OsStr::new(&staging_name))
            .map_err(|_| GenerationRootAdmissionErrorV1::Io)?;
        let staging_dir = {
            let fd = rustix::fs::openat(
                &generations_dir.directory,
                &staging_name,
                rustix::fs::OFlags::RDONLY
                    | rustix::fs::OFlags::CLOEXEC
                    | rustix::fs::OFlags::NOFOLLOW
                    | rustix::fs::OFlags::DIRECTORY
                    | rustix::fs::OFlags::NONBLOCK,
                rustix::fs::Mode::empty(),
            )
            .map_err(|_| GenerationRootAdmissionErrorV1::Io)?;
            rustix::fs::fchmod(&fd, dir_mode).map_err(|_| GenerationRootAdmissionErrorV1::Io)?;
            drop(fd);
            generations_dir.descend(&staging_route)?
        };

        let authority_doc = GenerationAuthorityDocV1 {
            version: 1,
            generation_id: generation_id.to_owned(),
            payload_size: payload_len,
            payload_crc32,
        };
        let authority_bytes =
            serde_json::to_vec(&authority_doc).map_err(|_| GenerationRootAdmissionErrorV1::Io)?;

        write_new_regular_file(
            &staging_dir.directory,
            PAYLOAD_FILE,
            payload,
            file_mode,
            policy.require_durable_sync,
        )?;
        write_new_regular_file(
            &staging_dir.directory,
            AUTHORITY_FILE,
            &authority_bytes,
            file_mode,
            policy.require_durable_sync,
        )?;
        if policy.require_durable_sync {
            staging_dir
                .directory
                .sync_all()
                .map_err(|_| GenerationRootAdmissionErrorV1::Io)?;
        }
        drop(staging_dir);

        // Re-verify root identity and mount policy right before promoting the
        // generation and swapping the activation pointer.
        self.verify_root_identity()?;
        policy.mount_policy.check(&self.mount_info, true)?;

        rustix::fs::renameat(
            &generations_dir.directory,
            &staging_name,
            &generations_dir.directory,
            generation_id,
        )
        .map_err(|_| GenerationRootAdmissionErrorV1::Io)?;
        if policy.require_durable_sync {
            generations_dir
                .directory
                .sync_all()
                .map_err(|_| GenerationRootAdmissionErrorV1::Io)?;
        }

        let pointer_doc = CurrentPointerDocV1 {
            version: 1,
            active_generation: generation_id.to_owned(),
            payload_size: payload_len,
            payload_crc32,
        };
        let pointer_bytes =
            serde_json::to_vec(&pointer_doc).map_err(|_| GenerationRootAdmissionErrorV1::Io)?;
        write_replacing_regular_file(
            &self.directory,
            CURRENT_POINTER_TMP,
            &pointer_bytes,
            file_mode,
            policy.require_durable_sync,
        )?;

        self.verify_root_identity()?;
        rustix::fs::renameat(
            &self.directory,
            CURRENT_POINTER_TMP,
            &self.directory,
            CURRENT_POINTER_FILE,
        )
        .map_err(|_| GenerationRootAdmissionErrorV1::Io)?;
        if policy.require_durable_sync {
            self.directory
                .sync_all()
                .map_err(|_| GenerationRootAdmissionErrorV1::Io)?;
        }

        // Reopen through the verified capability boundary before emitting a
        // durability receipt.
        let opened = self.open_active_generation(policy.file_policy)?;
        if opened.generation_id != generation_id || opened.payload_crc32 != payload_crc32 {
            return Err(GenerationRootAdmissionErrorV1::CorruptGeneration);
        }
        Ok(GenerationReceiptV1 {
            generation_id: opened.generation_id,
            root_device: self.device,
            root_inode: self.inode,
            authority_witness: opened.authority.witness(),
            payload_witness: opened.payload.witness(),
            payload_crc32: opened.payload_crc32,
            mount_fstype: self.mount_info.fstype.clone(),
            platform: self.mount_info.platform,
        })
    }

    /// Typed stub for unsupported qualification targets.
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    pub fn publish_generation(
        &self,
        generation_id: &str,
        payload: &[u8],
        policy: GenerationPublicationPolicyV1,
    ) -> Result<GenerationReceiptV1, GenerationRootAdmissionErrorV1> {
        let _ = (generation_id, payload, policy);
        Err(GenerationRootAdmissionErrorV1::UnsupportedPlatform)
    }

    /// Open and verify the currently active generation strictly through this
    /// trusted directory descriptor.
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    pub fn open_active_generation(
        &self,
        file_policy: GenerationRootFilePolicyV1,
    ) -> Result<OpenedGenerationV1, GenerationRootAdmissionErrorV1> {
        self.verify_root_identity()?;
        let metadata_policy = GenerationRootFilePolicyV1 {
            expected_uid: file_policy.expected_uid,
            expected_mode: file_policy.expected_mode,
            max_bytes: METADATA_MAX_BYTES,
        };
        let pointer_file =
            self.read_regular_file(OsStr::new(CURRENT_POINTER_FILE), metadata_policy)?;
        let pointer: CurrentPointerDocV1 = serde_json::from_slice(pointer_file.bytes())
            .map_err(|_| GenerationRootAdmissionErrorV1::CorruptGeneration)?;
        if pointer.version != 1 {
            return Err(GenerationRootAdmissionErrorV1::CorruptGeneration);
        }
        validate_generation_id(&pointer.active_generation)?;

        let gen_route = GenerationRootRouteV1::parse(
            Path::new(GENERATIONS_DIR)
                .join(&pointer.active_generation)
                .as_path(),
        )
        .map_err(|_| GenerationRootAdmissionErrorV1::CorruptGeneration)?;
        let gen_dir = self.descend(&gen_route)?;
        let authority_file =
            gen_dir.read_regular_file(OsStr::new(AUTHORITY_FILE), metadata_policy)?;
        let authority: GenerationAuthorityDocV1 = serde_json::from_slice(authority_file.bytes())
            .map_err(|_| GenerationRootAdmissionErrorV1::CorruptGeneration)?;
        if authority.version != 1
            || authority.generation_id != pointer.active_generation
            || authority.payload_size != pointer.payload_size
            || authority.payload_crc32 != pointer.payload_crc32
        {
            return Err(GenerationRootAdmissionErrorV1::CorruptGeneration);
        }

        let payload_file = gen_dir.read_regular_file(OsStr::new(PAYLOAD_FILE), file_policy)?;
        let actual_len = u64::try_from(payload_file.bytes().len())
            .map_err(|_| GenerationRootAdmissionErrorV1::CorruptGeneration)?;
        let actual_crc = crc32fast::hash(payload_file.bytes());
        if actual_len != authority.payload_size || actual_crc != authority.payload_crc32 {
            return Err(GenerationRootAdmissionErrorV1::CorruptGeneration);
        }

        Ok(OpenedGenerationV1 {
            generation_id: pointer.active_generation,
            root_device: self.device,
            root_inode: self.inode,
            authority: authority_file,
            payload: payload_file,
            payload_crc32: actual_crc,
        })
    }

    /// Typed stub for unsupported qualification targets.
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    pub fn open_active_generation(
        &self,
        file_policy: GenerationRootFilePolicyV1,
    ) -> Result<OpenedGenerationV1, GenerationRootAdmissionErrorV1> {
        let _ = file_policy;
        Err(GenerationRootAdmissionErrorV1::UnsupportedPlatform)
    }

    /// Recover from interrupted publication on either side of activation.
    ///
    /// Removes incomplete `.staging-*` directories and orphaned `.CURRENT.tmp`
    /// pointer files strictly via descriptor-relative `unlinkat` without
    /// modifying any published generation, then verifies and returns the single
    /// active generation (if any).
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    pub fn recover_active_generation(
        &self,
        file_policy: GenerationRootFilePolicyV1,
    ) -> Result<GenerationRecoveryReportV1, GenerationRootAdmissionErrorV1> {
        self.verify_root_identity()?;
        if self.mount_info.read_only {
            return Err(GenerationRootAdmissionErrorV1::UnsupportedMountPolicy);
        }

        let mut removed_temp_pointer = false;
        match rustix::fs::unlinkat(
            &self.directory,
            CURRENT_POINTER_TMP,
            rustix::fs::AtFlags::empty(),
        ) {
            Ok(()) => removed_temp_pointer = true,
            Err(rustix::io::Errno::NOENT) => {}
            Err(_) => return Err(GenerationRootAdmissionErrorV1::Io),
        }

        let mut removed_staging_dirs = Vec::new();
        let generations_route = GenerationRootRouteV1::from_component(OsStr::new(GENERATIONS_DIR))
            .map_err(|_| GenerationRootAdmissionErrorV1::Io)?;
        match self.descend(&generations_route) {
            Ok(generations_dir) => {
                let entries = read_dir_names(&generations_dir.directory)?;
                for entry in entries {
                    let Some(name) = entry.to_str() else {
                        continue;
                    };
                    if name.starts_with(STAGING_PREFIX) {
                        remove_generation_dir_contents(&generations_dir, name)?;
                        removed_staging_dirs.push(name.to_owned());
                    }
                }
                if !removed_staging_dirs.is_empty() {
                    generations_dir
                        .directory
                        .sync_all()
                        .map_err(|_| GenerationRootAdmissionErrorV1::Io)?;
                }
            }
            Err(GenerationRootAdmissionErrorV1::NotFound) => {}
            Err(other) => return Err(other),
        }
        if removed_temp_pointer {
            self.directory
                .sync_all()
                .map_err(|_| GenerationRootAdmissionErrorV1::Io)?;
        }

        let active = match self.open_active_generation(file_policy) {
            Ok(opened) => Some(opened),
            Err(GenerationRootAdmissionErrorV1::NotFound) => None,
            Err(other) => return Err(other),
        };

        Ok(GenerationRecoveryReportV1 {
            active,
            removed_staging_dirs,
            removed_temp_pointer,
        })
    }

    /// Typed stub for unsupported qualification targets.
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    pub fn recover_active_generation(
        &self,
        file_policy: GenerationRootFilePolicyV1,
    ) -> Result<GenerationRecoveryReportV1, GenerationRootAdmissionErrorV1> {
        let _ = file_policy;
        Err(GenerationRootAdmissionErrorV1::UnsupportedPlatform)
    }

    /// Retire an inactive generation strictly via descriptor-relative unlinks.
    ///
    /// Refuses with [`GenerationRootAdmissionErrorV1::ActiveGeneration`] if
    /// `generation_id` is currently referenced by `CURRENT`.
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    pub fn retire_generation(
        &self,
        generation_id: &str,
        file_policy: GenerationRootFilePolicyV1,
    ) -> Result<(), GenerationRootAdmissionErrorV1> {
        validate_generation_id(generation_id)?;
        self.verify_root_identity()?;
        if self.mount_info.read_only {
            return Err(GenerationRootAdmissionErrorV1::UnsupportedMountPolicy);
        }

        match self.open_active_generation(file_policy) {
            Ok(active) if active.generation_id == generation_id => {
                return Err(GenerationRootAdmissionErrorV1::ActiveGeneration);
            }
            Ok(_) | Err(GenerationRootAdmissionErrorV1::NotFound) => {}
            Err(other) => return Err(other),
        }

        let generations_route = GenerationRootRouteV1::from_component(OsStr::new(GENERATIONS_DIR))
            .map_err(|_| GenerationRootAdmissionErrorV1::Io)?;
        let generations_dir = self.descend(&generations_route)?;
        remove_generation_dir_contents(&generations_dir, generation_id)?;
        generations_dir
            .directory
            .sync_all()
            .map_err(|_| GenerationRootAdmissionErrorV1::Io)?;
        Ok(())
    }

    /// Typed stub for unsupported qualification targets.
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    pub fn retire_generation(
        &self,
        generation_id: &str,
        file_policy: GenerationRootFilePolicyV1,
    ) -> Result<(), GenerationRootAdmissionErrorV1> {
        let _ = (generation_id, file_policy);
        Err(GenerationRootAdmissionErrorV1::UnsupportedPlatform)
    }

    /// List committed (non-staging) generation identifiers under this trusted
    /// root in deterministic sorted order.
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    pub fn list_generations(&self) -> Result<Vec<String>, GenerationRootAdmissionErrorV1> {
        self.verify_root_identity()?;
        let generations_route = GenerationRootRouteV1::from_component(OsStr::new(GENERATIONS_DIR))
            .map_err(|_| GenerationRootAdmissionErrorV1::Io)?;
        let generations_dir = match self.descend(&generations_route) {
            Ok(dir) => dir,
            Err(GenerationRootAdmissionErrorV1::NotFound) => return Ok(Vec::new()),
            Err(other) => return Err(other),
        };
        let mut names = Vec::new();
        for entry in read_dir_names(&generations_dir.directory)? {
            if let Some(name) = entry.to_str()
                && !name.starts_with('.')
            {
                names.push(name.to_owned());
            }
        }
        names.sort();
        Ok(names)
    }

    /// Typed stub for unsupported qualification targets.
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    pub fn list_generations(&self) -> Result<Vec<String>, GenerationRootAdmissionErrorV1> {
        Err(GenerationRootAdmissionErrorV1::UnsupportedPlatform)
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    fn ensure_generations_dir(&self, sync: bool) -> Result<Self, GenerationRootAdmissionErrorV1> {
        let dir_mode = mode_from_u32(self.directory_policy.expected_mode);
        match rustix::fs::mkdirat(&self.directory, GENERATIONS_DIR, dir_mode) {
            Ok(()) => {
                let fd = rustix::fs::openat(
                    &self.directory,
                    GENERATIONS_DIR,
                    rustix::fs::OFlags::RDONLY
                        | rustix::fs::OFlags::CLOEXEC
                        | rustix::fs::OFlags::NOFOLLOW
                        | rustix::fs::OFlags::DIRECTORY
                        | rustix::fs::OFlags::NONBLOCK,
                    rustix::fs::Mode::empty(),
                )
                .map_err(|_| GenerationRootAdmissionErrorV1::Io)?;
                rustix::fs::fchmod(&fd, dir_mode)
                    .map_err(|_| GenerationRootAdmissionErrorV1::Io)?;
                drop(fd);
                if sync {
                    self.directory
                        .sync_all()
                        .map_err(|_| GenerationRootAdmissionErrorV1::Io)?;
                }
            }
            Err(rustix::io::Errno::EXIST) => {}
            Err(rustix::io::Errno::NOENT | rustix::io::Errno::STALE) => {
                return Err(GenerationRootAdmissionErrorV1::IdentityChanged);
            }
            Err(_) => return Err(GenerationRootAdmissionErrorV1::Io),
        }
        let route = GenerationRootRouteV1::from_component(OsStr::new(GENERATIONS_DIR))
            .map_err(|_| GenerationRootAdmissionErrorV1::Io)?;
        self.descend(&route)
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    fn generation_exists_in(
        &self,
        generations_dir: &Self,
        generation_id: &str,
    ) -> Result<bool, GenerationRootAdmissionErrorV1> {
        let _ = self;
        match rustix::fs::openat(
            &generations_dir.directory,
            generation_id,
            rustix::fs::OFlags::RDONLY
                | rustix::fs::OFlags::CLOEXEC
                | rustix::fs::OFlags::NOFOLLOW
                | rustix::fs::OFlags::NONBLOCK,
            rustix::fs::Mode::empty(),
        ) {
            Ok(_) => Ok(true),
            Err(rustix::io::Errno::NOENT) => Ok(false),
            Err(rustix::io::Errno::LOOP | rustix::io::Errno::NOTDIR) => {
                Err(GenerationRootAdmissionErrorV1::NotDirectory)
            }
            Err(_) => Err(GenerationRootAdmissionErrorV1::Io),
        }
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn validate_generation_id(generation_id: &str) -> Result<(), GenerationRootAdmissionErrorV1> {
    if generation_id.is_empty() || generation_id.starts_with('.') {
        return Err(GenerationRootAdmissionErrorV1::Io);
    }
    GenerationRootRouteV1::from_component(OsStr::new(generation_id))
        .map_err(|_| GenerationRootAdmissionErrorV1::Io)?;
    Ok(())
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn write_new_regular_file(
    dir: &File,
    name: &str,
    bytes: &[u8],
    mode: rustix::fs::Mode,
    sync: bool,
) -> Result<(), GenerationRootAdmissionErrorV1> {
    let fd = rustix::fs::openat(
        dir,
        name,
        rustix::fs::OFlags::WRONLY
            | rustix::fs::OFlags::CREATE
            | rustix::fs::OFlags::EXCL
            | rustix::fs::OFlags::CLOEXEC
            | rustix::fs::OFlags::NOFOLLOW,
        mode,
    )
    .map_err(|_| GenerationRootAdmissionErrorV1::Io)?;
    rustix::fs::fchmod(&fd, mode).map_err(|_| GenerationRootAdmissionErrorV1::Io)?;
    let mut file = File::from(fd);
    file.write_all(bytes)
        .map_err(|_| GenerationRootAdmissionErrorV1::Io)?;
    if sync {
        file.sync_all()
            .map_err(|_| GenerationRootAdmissionErrorV1::Io)?;
    }
    Ok(())
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn write_replacing_regular_file(
    dir: &File,
    name: &str,
    bytes: &[u8],
    mode: rustix::fs::Mode,
    sync: bool,
) -> Result<(), GenerationRootAdmissionErrorV1> {
    match rustix::fs::unlinkat(dir, name, rustix::fs::AtFlags::empty()) {
        Ok(()) | Err(rustix::io::Errno::NOENT) => {}
        Err(_) => return Err(GenerationRootAdmissionErrorV1::Io),
    }
    write_new_regular_file(dir, name, bytes, mode, sync)
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn remove_generation_dir_contents(
    generations_dir: &GenerationRootCapabilityV1,
    dir_name: &str,
) -> Result<(), GenerationRootAdmissionErrorV1> {
    let child_route = GenerationRootRouteV1::from_component(OsStr::new(dir_name))
        .map_err(|_| GenerationRootAdmissionErrorV1::Io)?;
    let child_dir = generations_dir.descend(&child_route)?;
    for entry in read_dir_names(&child_dir.directory)? {
        rustix::fs::unlinkat(&child_dir.directory, &entry, rustix::fs::AtFlags::empty())
            .map_err(|_| GenerationRootAdmissionErrorV1::Io)?;
    }
    drop(child_dir);
    rustix::fs::unlinkat(
        &generations_dir.directory,
        dir_name,
        rustix::fs::AtFlags::REMOVEDIR,
    )
    .map_err(|_| GenerationRootAdmissionErrorV1::Io)?;
    Ok(())
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn read_dir_names(directory: &File) -> Result<Vec<OsString>, GenerationRootAdmissionErrorV1> {
    use std::ffi::CStr;
    use std::os::fd::{FromRawFd as _, IntoRawFd as _};
    use std::os::unix::ffi::OsStringExt as _;

    struct DirGuard(*mut libc::DIR);
    impl Drop for DirGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` was returned by `libc::fdopendir` and has not been closed.
                unsafe {
                    libc::closedir(self.0);
                }
            }
        }
    }

    // Open an independent directory file description at offset 0 so concurrent
    // or repeated enumerations never disturb the root descriptor's offset.
    let dup_fd = rustix::fs::openat(
        directory,
        ".",
        rustix::fs::OFlags::RDONLY | rustix::fs::OFlags::CLOEXEC | rustix::fs::OFlags::DIRECTORY,
        rustix::fs::Mode::empty(),
    )
    .map_err(|_| GenerationRootAdmissionErrorV1::Io)?;
    let raw_fd = dup_fd.into_raw_fd();
    // SAFETY: `raw_fd` is a valid open directory fd owned exclusively here.
    let dir_ptr = unsafe { libc::fdopendir(raw_fd) };
    if dir_ptr.is_null() {
        // SAFETY: `fdopendir` failed, so we still own `raw_fd` and must close it.
        let _ = unsafe { File::from_raw_fd(raw_fd) };
        return Err(GenerationRootAdmissionErrorV1::Io);
    }
    let guard = DirGuard(dir_ptr);
    let mut names = Vec::new();
    loop {
        // SAFETY: `guard.0` is a live `DIR*` exclusively owned by this function.
        let entry = unsafe { libc::readdir(guard.0) };
        if entry.is_null() {
            break;
        }
        // SAFETY: `entry` is non-null and `d_name` is NUL-terminated per POSIX.
        let name_bytes = unsafe { CStr::from_ptr((*entry).d_name.as_ptr()).to_bytes() };
        if matches!(name_bytes, b"." | b"..") {
            continue;
        }
        names.push(OsString::from_vec(name_bytes.to_vec()));
    }
    names.sort();
    Ok(names)
}

#[cfg(target_os = "linux")]
fn dev_to_u64(dev: u64) -> u64 {
    dev
}

#[cfg(target_os = "macos")]
fn dev_to_u64(dev: i32) -> u64 {
    u64::from(u32::from_ne_bytes(dev.to_ne_bytes()))
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn widen_u64(value: impl Into<u64>) -> u64 {
    value.into()
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn widen_mode(mode: impl Into<u32>) -> u32 {
    mode.into()
}

#[cfg(target_os = "linux")]
fn mode_from_u32(mode: u32) -> rustix::fs::Mode {
    rustix::fs::Mode::from_raw_mode(mode & 0o7777)
}

#[cfg(target_os = "macos")]
#[allow(clippy::cast_possible_truncation)]
fn mode_from_u32(mode: u32) -> rustix::fs::Mode {
    // Masking with 0o7777 guarantees the value is in 0..=0x0fff, which always fits in u16.
    rustix::fs::Mode::from_raw_mode((mode & 0o7777) as u16)
}

#[cfg(target_os = "linux")]
fn inspect_directory_mount(
    directory: &File,
) -> Result<GenerationRootMountInfoV1, GenerationRootAdmissionErrorV1> {
    let fs_info = rustix::fs::fstatfs(directory).map_err(|_| GenerationRootAdmissionErrorV1::Io)?;
    let vfs_info =
        rustix::fs::fstatvfs(directory).map_err(|_| GenerationRootAdmissionErrorV1::Io)?;
    let (fstype, kind) = classify_linux_fs_magic(fs_info.f_type);
    let read_only = vfs_info
        .f_flag
        .contains(rustix::fs::StatVfsMountFlags::RDONLY);
    let noatime = vfs_info
        .f_flag
        .contains(rustix::fs::StatVfsMountFlags::NOATIME);
    Ok(GenerationRootMountInfoV1 {
        fstype: fstype.to_owned(),
        kind,
        read_only,
        noatime,
        platform: "linux",
    })
}

#[cfg(target_os = "linux")]
fn classify_linux_fs_magic(magic: i64) -> (&'static str, GenerationRootMountKindV1) {
    match magic {
        0x0000_ef53 => ("ext4", GenerationRootMountKindV1::Local),
        0x5846_5342 => ("xfs", GenerationRootMountKindV1::Local),
        0x9123_683e => ("btrfs", GenerationRootMountKindV1::Local),
        0x2fc1_2fc1 => ("zfs", GenerationRootMountKindV1::Local),
        0xf2f5_2010 => ("f2fs", GenerationRootMountKindV1::Local),
        0x3153_464a => ("jfs", GenerationRootMountKindV1::Local),
        0x5265_4973 => ("reiserfs", GenerationRootMountKindV1::Local),
        0xca45_1a4e => ("bcachefs", GenerationRootMountKindV1::Local),
        0x0000_4d44 => ("vfat", GenerationRootMountKindV1::Local),
        0x5346_544e => ("ntfs", GenerationRootMountKindV1::Local),
        0x0102_1994 => ("tmpfs", GenerationRootMountKindV1::Memory),
        0x8584_58f6 => ("ramfs", GenerationRootMountKindV1::Memory),
        0x0000_6969 => ("nfs", GenerationRootMountKindV1::Network),
        0xff53_4d42 => ("cifs", GenerationRootMountKindV1::Network),
        0xfe53_4d42 => ("smb2", GenerationRootMountKindV1::Network),
        0x6573_5546 => ("fuse", GenerationRootMountKindV1::Network),
        0x0102_1997 => ("9p", GenerationRootMountKindV1::Network),
        0x0000_9fa0 => ("proc", GenerationRootMountKindV1::Virtual),
        0x6265_6572 => ("sysfs", GenerationRootMountKindV1::Virtual),
        0x0000_1cd1 => ("devpts", GenerationRootMountKindV1::Virtual),
        0x6462_6720 => ("debugfs", GenerationRootMountKindV1::Virtual),
        0x7472_6163 => ("tracefs", GenerationRootMountKindV1::Virtual),
        0x7363_6673 => ("securityfs", GenerationRootMountKindV1::Virtual),
        0x0027_e0eb => ("cgroup", GenerationRootMountKindV1::Virtual),
        0x6367_7270 => ("cgroup2", GenerationRootMountKindV1::Virtual),
        0x0000_0187 => ("autofs", GenerationRootMountKindV1::Virtual),
        0x794c_7630 => ("overlay", GenerationRootMountKindV1::Virtual),
        _ => ("unknown", GenerationRootMountKindV1::Unknown),
    }
}

#[cfg(target_os = "macos")]
fn inspect_directory_mount(
    directory: &File,
) -> Result<GenerationRootMountInfoV1, GenerationRootAdmissionErrorV1> {
    let buf = rustix::fs::fstatfs(directory).map_err(|_| GenerationRootAdmissionErrorV1::Io)?;
    let fstype_bytes: Vec<u8> = buf
        .f_fstypename
        .iter()
        .take_while(|&&ch| ch != 0)
        .map(|&ch| u8::from_ne_bytes(ch.to_ne_bytes()))
        .collect();
    let fstype = String::from_utf8_lossy(&fstype_bytes).into_owned();
    let flags = buf.f_flags;
    let is_local = (flags & (libc::MNT_LOCAL as u32)) != 0;
    let kind = match fstype.as_str() {
        "apfs" | "hfs" | "hfsplus" | "msdos" | "exfat" | "ntfs" => GenerationRootMountKindV1::Local,
        "tmpfs" | "ramfs" => GenerationRootMountKindV1::Memory,
        "nfs" | "smbfs" | "afpfs" | "webdav" | "osxfuse" | "macfuse" | "fuse" => {
            GenerationRootMountKindV1::Network
        }
        "devfs" | "autofs" | "volfs" | "fdesc" | "nullfs" => GenerationRootMountKindV1::Virtual,
        _ if is_local => GenerationRootMountKindV1::Local,
        _ => GenerationRootMountKindV1::Unknown,
    };
    let read_only = (flags & (libc::MNT_RDONLY as u32)) != 0;
    let noatime = (flags & (libc::MNT_NOATIME as u32)) != 0;
    Ok(GenerationRootMountInfoV1 {
        fstype,
        kind,
        read_only,
        noatime,
        platform: "macos",
    })
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn witnesses_consistent(
    before: GenerationRootFileWitnessV1,
    after: GenerationRootFileWitnessV1,
    enforce_atime: bool,
) -> bool {
    let structural_equal = before.device == after.device
        && before.inode == after.inode
        && before.mode == after.mode
        && before.links == after.links
        && before.uid == after.uid
        && before.gid == after.gid
        && before.size == after.size
        && before.mtime == after.mtime
        && before.ctime == after.ctime;
    if enforce_atime {
        structural_equal && before.atime == after.atime
    } else {
        structural_equal
    }
}

#[cfg(target_os = "linux")]
const fn nsec_to_u64(nsec: u64) -> u64 {
    nsec
}

#[cfg(target_os = "macos")]
fn nsec_to_u64(nsec: i64) -> u64 {
    u64::try_from(nsec).unwrap_or(0)
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn file_witness(
    file: &File,
) -> Result<GenerationRootFileWitnessV1, GenerationRootAdmissionErrorV1> {
    let stat = rustix::fs::fstat(file).map_err(|_| GenerationRootAdmissionErrorV1::Io)?;
    let size =
        u64::try_from(stat.st_size).map_err(|_| GenerationRootAdmissionErrorV1::UnsafeFileType)?;
    let links = widen_u64(stat.st_nlink);
    let mtime_nsec = nsec_to_u64(stat.st_mtime_nsec);
    let ctime_nsec = nsec_to_u64(stat.st_ctime_nsec);
    let atime_nsec = nsec_to_u64(stat.st_atime_nsec);
    Ok(GenerationRootFileWitnessV1 {
        device: dev_to_u64(stat.st_dev),
        inode: widen_u64(stat.st_ino),
        mode: widen_mode(stat.st_mode),
        // `st_nlink` width follows the target ABI (`u64` on x86_64 Linux, `u32`
        // on aarch64 Linux, `u16` on macOS), so widen at this boundary.
        links,
        uid: stat.st_uid,
        gid: stat.st_gid,
        size,
        mtime: (stat.st_mtime, mtime_nsec),
        ctime: (stat.st_ctime, ctime_nsec),
        atime: (stat.st_atime, atime_nsec),
    })
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn validate_file_policy(
    witness: GenerationRootFileWitnessV1,
    root_device: u64,
    policy: GenerationRootFilePolicyV1,
) -> Result<(), GenerationRootAdmissionErrorV1> {
    if witness.device != root_device {
        return Err(GenerationRootAdmissionErrorV1::CrossDevice);
    }
    if (witness.mode & S_IFMT_MASK) != S_IFREG_BITS || witness.links != 1 {
        return Err(GenerationRootAdmissionErrorV1::UnsafeFileType);
    }
    if witness.uid != policy.expected_uid {
        return Err(GenerationRootAdmissionErrorV1::OwnerMismatch);
    }
    if witness.mode & 0o7777 != policy.expected_mode {
        return Err(GenerationRootAdmissionErrorV1::ModeMismatch);
    }
    if witness.size > policy.max_bytes {
        return Err(GenerationRootAdmissionErrorV1::FileTooLarge);
    }
    Ok(())
}

#[cfg(unix)]
fn validate_unix_route_bytes(route: &OsStr) -> Result<(), GenerationRootRouteErrorV1> {
    use std::os::unix::ffi::OsStrExt as _;

    let bytes = route.as_bytes();
    if bytes.is_empty() {
        return Err(GenerationRootRouteErrorV1::Empty);
    }
    if bytes.contains(&0) {
        return Err(GenerationRootRouteErrorV1::NulByte);
    }
    if bytes
        .split(|byte| *byte == b'/')
        .any(|component| component.is_empty() || matches!(component, b"." | b".."))
    {
        return Err(GenerationRootRouteErrorV1::UnsafeComponent);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    use super::{
        GenerationPublicationPolicyV1, GenerationRootAdmissionErrorV1, GenerationRootCapabilityV1,
        GenerationRootDirectoryPolicyV1, GenerationRootFilePolicyV1, GenerationRootMountPolicyV1,
    };
    use super::{
        GenerationRootMountInfoV1, GenerationRootMountKindV1, GenerationRootRouteErrorV1,
        GenerationRootRouteV1,
    };
    use std::ffi::OsStr;
    use std::path::Path;

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    fn admit_test_root(directory: &Path) -> GenerationRootCapabilityV1 {
        use std::fs::{self, File};
        use std::os::unix::fs::MetadataExt as _;

        let metadata = fs::metadata(directory).expect("trusted root metadata");
        GenerationRootCapabilityV1::from_trusted_directory(
            File::open(directory).expect("open trusted root descriptor"),
            GenerationRootDirectoryPolicyV1 {
                expected_uid: metadata.uid(),
                expected_mode: metadata.mode() & 0o7777,
            },
        )
        .expect("admit private test root")
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    fn default_test_pub_policy(uid: u32) -> GenerationPublicationPolicyV1 {
        GenerationPublicationPolicyV1 {
            file_policy: GenerationRootFilePolicyV1 {
                expected_uid: uid,
                expected_mode: 0o600,
                max_bytes: 64 * 1024,
            },
            mount_policy: GenerationRootMountPolicyV1::standard(),
            require_durable_sync: true,
        }
    }

    #[test]
    fn route_preserves_normal_component_order_without_filesystem_access() {
        let route = GenerationRootRouteV1::parse(Path::new("generations/0007/AUTHORITY"))
            .expect("normal relative route");
        let names: Vec<_> = route
            .components()
            .iter()
            .map(|component| component.to_string_lossy())
            .collect();
        assert_eq!(names, ["generations", "0007", "AUTHORITY"]);
    }

    #[test]
    fn route_rejects_ambiguous_components_before_descriptor_open() {
        assert_eq!(
            GenerationRootRouteV1::parse(Path::new("")),
            Err(GenerationRootRouteErrorV1::Empty)
        );
        for route in [".", "..", "a/./b", "a/../b", "/absolute", "a//b", "a/"] {
            assert_eq!(
                GenerationRootRouteV1::parse(Path::new(route)),
                Err(GenerationRootRouteErrorV1::UnsafeComponent),
                "route {route:?} must never be normalized into an admitted capability route"
            );
        }
    }

    #[test]
    fn single_component_constructor_refuses_separators() {
        assert_eq!(
            GenerationRootRouteV1::from_component(OsStr::new("AUTHORITY/next")),
            Err(GenerationRootRouteErrorV1::UnsafeComponent)
        );
    }

    #[cfg(unix)]
    #[test]
    fn route_rejects_embedded_nul_without_lossy_conversion() {
        use std::os::unix::ffi::OsStrExt as _;

        let route = OsStr::from_bytes(b"AUTHORITY\0shadow");
        assert_eq!(
            GenerationRootRouteV1::from_component(route),
            Err(GenerationRootRouteErrorV1::NulByte)
        );
    }

    #[test]
    fn mount_policy_refuses_network_virtual_unknown_and_readonly_mounts() {
        let standard = super::GenerationRootMountPolicyV1::standard();
        let strict = super::GenerationRootMountPolicyV1::strict_local_only();

        let local_writable = GenerationRootMountInfoV1 {
            fstype: "apfs".to_owned(),
            kind: GenerationRootMountKindV1::Local,
            read_only: false,
            noatime: false,
            platform: "macos",
        };
        assert!(standard.check(&local_writable, true).is_ok());
        assert!(strict.check(&local_writable, true).is_ok());

        let tmpfs_writable = GenerationRootMountInfoV1 {
            fstype: "tmpfs".to_owned(),
            kind: GenerationRootMountKindV1::Memory,
            read_only: false,
            noatime: false,
            platform: "linux",
        };
        assert!(standard.check(&tmpfs_writable, true).is_ok());
        assert_eq!(
            strict.check(&tmpfs_writable, true),
            Err(super::GenerationRootAdmissionErrorV1::UnsupportedMountPolicy)
        );

        let local_readonly = GenerationRootMountInfoV1 {
            read_only: true,
            ..local_writable
        };
        assert_eq!(
            standard.check(&local_readonly, true),
            Err(super::GenerationRootAdmissionErrorV1::UnsupportedMountPolicy)
        );

        for (fstype, kind) in [
            ("nfs", GenerationRootMountKindV1::Network),
            ("devfs", GenerationRootMountKindV1::Virtual),
            ("unknown", GenerationRootMountKindV1::Unknown),
        ] {
            let mount = GenerationRootMountInfoV1 {
                fstype: fstype.to_owned(),
                kind,
                read_only: false,
                noatime: false,
                platform: "linux",
            };
            assert_eq!(
                standard.check(&mount, true),
                Err(super::GenerationRootAdmissionErrorV1::UnsupportedMountPolicy)
            );
        }
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[test]
    fn retained_file_is_descriptor_bound_and_policy_checked() {
        use std::fs::{self, File};
        use std::os::unix::fs::{MetadataExt as _, PermissionsExt as _};

        let directory = tempfile::tempdir().expect("temporary trusted root");
        let path = directory.path().join("AUTHORITY");
        fs::write(&path, b"immutable authority bytes").expect("write authority fixture");
        fs::set_permissions(&path, fs::Permissions::from_mode(0o600))
            .expect("restrict authority fixture mode");
        let metadata = fs::metadata(&path).expect("authority fixture metadata");
        let policy = GenerationRootFilePolicyV1 {
            expected_uid: metadata.uid(),
            expected_mode: 0o600,
            max_bytes: 4_096,
        };
        let root = admit_test_root(directory.path());
        let root_metadata = fs::metadata(directory.path()).expect("trusted root metadata");
        assert!(matches!(
            GenerationRootCapabilityV1::from_trusted_directory(
                File::open(directory.path()).expect("reopen trusted root descriptor"),
                GenerationRootDirectoryPolicyV1 {
                    expected_uid: root_metadata.uid(),
                    expected_mode: (root_metadata.mode() & 0o7777) ^ 0o100,
                },
            ),
            Err(GenerationRootAdmissionErrorV1::ModeMismatch)
        ));

        let retained = root
            .read_regular_file(OsStr::new("AUTHORITY"), policy)
            .expect("admit immutable authority file");
        assert_eq!(retained.bytes().as_ref(), b"immutable authority bytes");
        assert_eq!(retained.witness().uid, metadata.uid());
        assert_eq!(retained.witness().size, 25);
        #[cfg(target_os = "linux")]
        assert_eq!(
            retained.witness().atime,
            (
                metadata.atime(),
                u64::try_from(metadata.atime_nsec())
                    .expect("access-time nanoseconds are never negative"),
            ),
            "the retained descriptor witness includes access-time identity"
        );

        assert!(
            matches!(
                root.read_regular_file(
                    OsStr::new("AUTHORITY"),
                    GenerationRootFilePolicyV1 {
                        expected_uid: metadata.uid(),
                        expected_mode: 0o640,
                        max_bytes: 4_096,
                    },
                ),
                Err(GenerationRootAdmissionErrorV1::ModeMismatch)
            ),
            "mode policy is enforced from the retained descriptor, not path metadata"
        );
        assert!(matches!(
            root.read_regular_file(
                OsStr::new("AUTHORITY"),
                GenerationRootFilePolicyV1 {
                    expected_uid: metadata.uid().saturating_add(1),
                    expected_mode: 0o600,
                    max_bytes: 4_096,
                },
            ),
            Err(GenerationRootAdmissionErrorV1::OwnerMismatch)
        ));
        assert!(matches!(
            root.read_regular_file(
                OsStr::new("AUTHORITY"),
                GenerationRootFilePolicyV1 {
                    expected_uid: metadata.uid(),
                    expected_mode: 0o600,
                    max_bytes: 24,
                },
            ),
            Err(GenerationRootAdmissionErrorV1::FileTooLarge)
        ));
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[test]
    fn descriptor_open_refuses_a_final_symlink() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir().expect("temporary trusted root");
        symlink("elsewhere", directory.path().join("AUTHORITY"))
            .expect("create final symlink fixture");
        let root = admit_test_root(directory.path());
        assert!(matches!(
            root.read_regular_file(
                OsStr::new("AUTHORITY"),
                GenerationRootFilePolicyV1 {
                    expected_uid: 0,
                    expected_mode: 0o600,
                    max_bytes: 4_096,
                },
            ),
            Err(GenerationRootAdmissionErrorV1::UnsafeFileType)
        ));
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[test]
    fn descriptor_descent_keeps_normal_children_and_rejects_symlink_ancestors() {
        use std::fs;
        use std::os::unix::fs::{MetadataExt as _, PermissionsExt as _, symlink};

        let directory = tempfile::tempdir().expect("temporary trusted root");
        fs::create_dir(directory.path().join("generations")).expect("create child directory");
        let root_metadata = fs::metadata(directory.path()).expect("trusted root metadata");
        fs::set_permissions(
            directory.path().join("generations"),
            fs::Permissions::from_mode(root_metadata.mode() & 0o7777),
        )
        .expect("align child directory policy with trusted root");
        let root = admit_test_root(directory.path());
        let normal = GenerationRootRouteV1::parse(Path::new("generations"))
            .expect("normal descendant route");
        root.descend(&normal)
            .expect("descriptor-relative normal descent");

        symlink("generations", directory.path().join("redirect"))
            .expect("create ancestor symlink fixture");
        let redirected = GenerationRootRouteV1::parse(Path::new("redirect"))
            .expect("syntactically normal route");
        assert!(matches!(
            root.descend(&redirected),
            Err(GenerationRootAdmissionErrorV1::NotDirectory)
        ));
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[test]
    fn descriptor_descent_rejects_child_directory_mode_outside_root_policy() {
        use std::fs;
        use std::os::unix::fs::PermissionsExt as _;

        let directory = tempfile::tempdir().expect("temporary trusted root");
        let child = directory.path().join("untrusted-child");
        fs::create_dir(&child).expect("create child directory");
        fs::set_permissions(&child, fs::Permissions::from_mode(0o777))
            .expect("make child directory policy-incompatible");
        let root = admit_test_root(directory.path());
        let route = GenerationRootRouteV1::parse(Path::new("untrusted-child"))
            .expect("syntactically normal route");

        assert!(matches!(
            root.descend(&route),
            Err(GenerationRootAdmissionErrorV1::ModeMismatch)
        ));
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[test]
    fn descriptor_open_refuses_hardlinked_final_file() {
        use std::fs;
        use std::os::unix::fs::{MetadataExt as _, PermissionsExt as _};

        let directory = tempfile::tempdir().expect("temporary trusted root");
        let source = directory.path().join("source");
        let authority = directory.path().join("AUTHORITY");
        fs::write(&source, b"linked authority").expect("write source fixture");
        fs::set_permissions(&source, fs::Permissions::from_mode(0o600))
            .expect("restrict source fixture mode");
        fs::hard_link(&source, &authority).expect("create hardlink fixture");
        let metadata = fs::metadata(&authority).expect("authority hardlink metadata");
        let root = admit_test_root(directory.path());
        assert!(matches!(
            root.read_regular_file(
                OsStr::new("AUTHORITY"),
                GenerationRootFilePolicyV1 {
                    expected_uid: metadata.uid(),
                    expected_mode: 0o600,
                    max_bytes: 4_096,
                },
            ),
            Err(GenerationRootAdmissionErrorV1::UnsafeFileType)
        ));
    }

    /// Acceptance Test 1 (#86): create, publish, query, reopen after restart,
    /// and retire an isolated generation on both Linux and macOS.
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[test]
    fn create_publish_query_reopen_and_retire_isolated_generation() {
        use std::fs;
        use std::os::unix::fs::MetadataExt as _;

        let directory = tempfile::tempdir().expect("isolated generation root");
        let root_meta = fs::metadata(directory.path()).expect("root metadata");
        let uid = root_meta.uid();
        let pub_policy = default_test_pub_policy(uid);

        let expected_v1 = br#"{"docs":[{"id":"doc-1","score":0.99}]}"#;
        let expected_v2 = br#"{"docs":[{"id":"doc-1","score":0.99},{"id":"doc-2","score":0.85}]}"#;

        let (receipt_v1, root_device, root_inode) = {
            let root = admit_test_root(directory.path());
            let receipt = root
                .publish_generation("gen-0001", expected_v1, pub_policy)
                .expect("publish first generation");
            assert_eq!(receipt.generation_id, "gen-0001");
            assert_eq!(receipt.payload_crc32, crc32fast::hash(expected_v1));
            assert_eq!(receipt.root_device, root.device());
            assert_eq!(receipt.root_inode, root.inode());
            #[cfg(target_os = "linux")]
            assert_eq!(receipt.platform, "linux");
            #[cfg(target_os = "macos")]
            assert_eq!(receipt.platform, "macos");
            (receipt, root.device(), root.inode())
        };

        // Simulate restart: reopen a brand-new capability handle and verify
        // generation identity and payload bytes independently.
        let reopened_root = admit_test_root(directory.path());
        assert_eq!(reopened_root.device(), root_device);
        assert_eq!(reopened_root.inode(), root_inode);
        let opened_v1 = reopened_root
            .open_active_generation(pub_policy.file_policy)
            .expect("reopen active generation after restart");
        assert_eq!(opened_v1.generation_id, "gen-0001");
        assert_eq!(opened_v1.payload.bytes().as_ref(), expected_v1);
        assert_eq!(opened_v1.payload_crc32, receipt_v1.payload_crc32);

        // Retiring the active generation must be refused.
        assert_eq!(
            reopened_root.retire_generation("gen-0001", pub_policy.file_policy),
            Err(GenerationRootAdmissionErrorV1::ActiveGeneration)
        );
        // Re-publishing the same generation ID must also be refused.
        assert_eq!(
            reopened_root.publish_generation("gen-0001", expected_v2, pub_policy),
            Err(GenerationRootAdmissionErrorV1::ActiveGeneration)
        );

        // Publish gen-0002, then retire gen-0001 and verify after another reopen.
        let receipt_v2 = reopened_root
            .publish_generation("gen-0002", expected_v2, pub_policy)
            .expect("publish second generation");
        assert_eq!(receipt_v2.generation_id, "gen-0002");
        assert_eq!(
            reopened_root.list_generations().expect("list generations"),
            vec!["gen-0001".to_owned(), "gen-0002".to_owned()]
        );

        reopened_root
            .retire_generation("gen-0001", pub_policy.file_policy)
            .expect("retire superseded generation");
        assert_eq!(
            reopened_root.list_generations().expect("list after retire"),
            vec!["gen-0002".to_owned()]
        );
        drop(reopened_root);

        let final_root = admit_test_root(directory.path());
        let final_opened = final_root
            .open_active_generation(pub_policy.file_policy)
            .expect("reopen after retirement");
        assert_eq!(final_opened.generation_id, "gen-0002");
        assert_eq!(final_opened.payload.bytes().as_ref(), expected_v2);
    }

    /// Acceptance Test 2 (#86): changing the directory at the path or mutating
    /// root/child policy during publication binds strictly to the original
    /// descriptor or fails with a typed refusal, with no path-only fallback.
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[test]
    fn directory_or_policy_change_during_publication_uses_original_descriptor_or_refuses() {
        use std::fs;
        use std::os::unix::fs::{MetadataExt as _, PermissionsExt as _, symlink};

        let container = tempfile::tempdir().expect("container dir");
        let original_path = container.path().join("root-a");
        let relocated_path = container.path().join("root-a-relocated");
        let decoy_target = container.path().join("decoy-target");
        fs::create_dir(&original_path).expect("create original root");
        fs::set_permissions(&original_path, fs::Permissions::from_mode(0o700))
            .expect("restrict original root");

        let root_meta = fs::metadata(&original_path).expect("original metadata");
        let pub_policy = default_test_pub_policy(root_meta.uid());
        let root = admit_test_root(&original_path);

        // Swap the directory at `original_path` with a brand-new directory.
        fs::rename(&original_path, &relocated_path).expect("relocate original root");
        fs::create_dir(&original_path).expect("create replacement directory at old path");
        fs::set_permissions(&original_path, fs::Permissions::from_mode(0o700))
            .expect("restrict replacement dir");

        // Publication must target the originally authorized descriptor
        // (now at `relocated_path`), NEVER the replacement directory at `original_path`.
        let receipt = root
            .publish_generation("gen-pinned", b"pinned-payload", pub_policy)
            .expect("publish through pinned original descriptor");
        assert_eq!(receipt.root_inode, root.inode());
        assert!(
            relocated_path.join("CURRENT").exists(),
            "original authorized object received publication"
        );
        assert!(
            !original_path.join("CURRENT").exists(),
            "replacement directory at original path must remain completely untouched"
        );

        // Mutating the authorized root's mode outside policy must refuse publication.
        fs::set_permissions(&relocated_path, fs::Permissions::from_mode(0o755))
            .expect("widen root mode");
        assert_eq!(
            root.publish_generation("gen-after-chmod", b"blocked", pub_policy),
            Err(GenerationRootAdmissionErrorV1::ModeMismatch)
        );
        fs::set_permissions(&relocated_path, fs::Permissions::from_mode(0o700))
            .expect("restore root mode");

        // Replacing a child directory with a symlink must refuse with NotDirectory.
        let symlink_root_dir = container.path().join("root-symlink-child");
        fs::create_dir(&symlink_root_dir).expect("create symlink test root");
        fs::set_permissions(&symlink_root_dir, fs::Permissions::from_mode(0o700))
            .expect("restrict symlink test root");
        fs::create_dir(&decoy_target).expect("create decoy target");
        symlink(&decoy_target, symlink_root_dir.join("generations"))
            .expect("plant symlink generations dir");
        let symlink_root = admit_test_root(&symlink_root_dir);
        assert_eq!(
            symlink_root.publish_generation("gen-sym", b"blocked", pub_policy),
            Err(GenerationRootAdmissionErrorV1::NotDirectory)
        );

        // Unlinking an empty root out from under an open capability must refuse
        // with IdentityChanged (`st_nlink == 0`).
        let unlinked_dir = container.path().join("root-unlinked");
        fs::create_dir(&unlinked_dir).expect("create unlinked root");
        fs::set_permissions(&unlinked_dir, fs::Permissions::from_mode(0o700))
            .expect("restrict unlinked root");
        let unlinked_root = admit_test_root(&unlinked_dir);
        fs::remove_dir(&unlinked_dir).expect("unlink open root directory");
        assert_eq!(
            unlinked_root.publish_generation("gen-unlinked", b"blocked", pub_policy),
            Err(GenerationRootAdmissionErrorV1::IdentityChanged)
        );
    }

    /// Acceptance Test 3 (#86): interrupt publication on either side of
    /// activation, recover a single verified generation, and verify that
    /// unsupported mount configurations cannot return a durability receipt.
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[test]
    fn interrupted_publication_on_either_side_of_activation_recovers_single_verified_generation() {
        use std::fs;
        use std::os::unix::fs::{MetadataExt as _, PermissionsExt as _};

        let directory = tempfile::tempdir().expect("recovery test root");
        let root_meta = fs::metadata(directory.path()).expect("root metadata");
        let dir_mode = root_meta.mode() & 0o7777;
        let pub_policy = default_test_pub_policy(root_meta.uid());
        let root = admit_test_root(directory.path());

        // Publish baseline gen-0001.
        root.publish_generation("gen-0001", b"baseline-v1", pub_policy)
            .expect("publish baseline");

        // Side A: crash BEFORE activation — incomplete `.staging-gen-0002` +
        // orphaned `.CURRENT.tmp`, while `CURRENT` still points to `gen-0001`.
        let staging_v2 = directory
            .path()
            .join("generations")
            .join(".staging-gen-0002");
        fs::create_dir(&staging_v2).expect("create pre-activation staging");
        fs::set_permissions(&staging_v2, fs::Permissions::from_mode(dir_mode))
            .expect("align staging dir mode");
        fs::write(staging_v2.join("PAYLOAD"), b"partial-v2").expect("write partial payload");
        fs::write(directory.path().join(".CURRENT.tmp"), b"{truncated")
            .expect("write partial pointer");

        let pre_recovery = root
            .recover_active_generation(pub_policy.file_policy)
            .expect("recover pre-activation interruption");
        assert!(pre_recovery.removed_temp_pointer);
        assert_eq!(
            pre_recovery.removed_staging_dirs,
            vec![".staging-gen-0002".to_owned()]
        );
        let active_v1 = pre_recovery
            .active
            .expect("baseline gen-0001 must survive pre-activation crash");
        assert_eq!(active_v1.generation_id, "gen-0001");
        assert_eq!(active_v1.payload.bytes().as_ref(), b"baseline-v1");

        // Side B: crash AFTER activation — `gen-0002` is committed and active,
        // while a stale `.staging-gen-0003` and `.CURRENT.tmp` remain behind.
        root.publish_generation("gen-0002", b"activated-v2", pub_policy)
            .expect("publish activated v2");
        let staging_v3 = directory
            .path()
            .join("generations")
            .join(".staging-gen-0003");
        fs::create_dir(&staging_v3).expect("create post-activation staging");
        fs::set_permissions(&staging_v3, fs::Permissions::from_mode(dir_mode))
            .expect("align post-activation staging mode");
        fs::write(staging_v3.join("PAYLOAD"), b"partial-v3").expect("write partial v3");
        fs::write(directory.path().join(".CURRENT.tmp"), b"stale")
            .expect("write stale tmp pointer");

        let post_recovery = root
            .recover_active_generation(pub_policy.file_policy)
            .expect("recover post-activation interruption");
        assert!(post_recovery.removed_temp_pointer);
        assert_eq!(
            post_recovery.removed_staging_dirs,
            vec![".staging-gen-0003".to_owned()]
        );
        let active_v2 = post_recovery
            .active
            .expect("activated gen-0002 must survive post-activation crash");
        assert_eq!(active_v2.generation_id, "gen-0002");
        assert_eq!(active_v2.payload.bytes().as_ref(), b"activated-v2");

        // Unsupported mount configuration must never return a durability receipt
        // or write the rejected generation.
        let unsupported_policy = GenerationPublicationPolicyV1 {
            mount_policy: GenerationRootMountPolicyV1 {
                allow_local_mounts: false,
                allow_memory_mounts: false,
                allow_network_mounts: false,
                allow_virtual_mounts: false,
                allow_read_only_mounts: false,
            },
            ..pub_policy
        };
        assert_eq!(
            root.publish_generation("gen-unsupported", b"never-published", unsupported_policy),
            Err(GenerationRootAdmissionErrorV1::UnsupportedMountPolicy)
        );
        assert!(
            !directory
                .path()
                .join("generations")
                .join("gen-unsupported")
                .exists(),
            "unsupported mount refusal must not publish generation directory"
        );
    }
}
