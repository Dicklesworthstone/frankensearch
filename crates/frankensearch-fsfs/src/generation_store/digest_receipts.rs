//! Opt-in, bounded admission cache for immutable cooperative-local bundles.
//!
//! The authenticated manifest remains authoritative. A receipt only substitutes
//! a prior byte-read for a selected admission; it never populates `digest_memo`
//! and is not consulted by sealing, recovery, explicit retained verification,
//! copy verification or retention. Cache defects are ordinary cache misses.

use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::os::unix::fs::DirBuilderExt;
use std::path::Path;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use asupersync::Cx;
use frankensearch_core::SearchResult;
use frankensearch_storage::ContentHasher;
use serde::{Deserialize, Serialize};

use super::digest_memo::{self, Stamp};
use super::{
    Artifact, MAX_ARTIFACTS, checkpoint, hash_file_with_checkpoint, invalid, inventory_paths,
    map_inventory_files, open_regular, read_bounded_regular, require_directory,
};

const DIRECTORY: &str = "digest-receipts";
// Only selected admission uses this cache. A single slot bounds disk use
// across arbitrarily many publications, without adding a cache-GC protocol.
const FILE: &str = "selected.v1";
const SCHEMA_VERSION: u16 = 1;
const MAX_RECEIPT_BYTES: u64 = 32 * 1024 * 1024;
const TRUST_WINDOW: Duration = Duration::from_secs(7 * 24 * 60 * 60);

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Receipt {
    schema_version: u16,
    generation: String,
    manifest_sha256: String,
    files: Vec<VerifiedFile>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct VerifiedFile {
    path: String,
    sha256: String,
    stamp: Stamp,
    read_seconds: u64,
    read_nanos: u32,
}

impl VerifiedFile {
    fn read_at(&self) -> Option<SystemTime> {
        (self.read_nanos < 1_000_000_000)
            .then(|| Duration::new(self.read_seconds, self.read_nanos))
            .and_then(|elapsed| UNIX_EPOCH.checked_add(elapsed))
    }

    fn admits(&self, expected: &Artifact, stamp: Stamp, now: SystemTime) -> bool {
        self.path == expected.path
            && self.sha256 == expected.sha256
            && self.stamp.bytes() == expected.bytes
            && self.stamp == stamp
            && self.read_at().is_some_and(|read_at| {
                stamp.settled_before(read_at)
                    && now
                        .duration_since(read_at)
                        .is_ok_and(|age| age <= TRUST_WINDOW)
            })
    }
}

/// The read timestamp comes from the live memo, not from the time this
/// function inspected it. In particular a receipt hit cannot create an entry.
fn verified_entry(path: &Path, artifact: &Artifact) -> Option<VerifiedFile> {
    let stamp = Stamp::of(&open_regular(path).ok()?.metadata().ok()?);
    let (sha256, read_at) = digest_memo::recall_verified(&stamp)?;
    if stamp.bytes() != artifact.bytes || ContentHasher::to_hex(&sha256) != artifact.sha256 {
        return None;
    }
    let elapsed = read_at.duration_since(UNIX_EPOCH).ok()?;
    let entry = VerifiedFile {
        path: artifact.path.clone(),
        sha256: artifact.sha256.clone(),
        stamp,
        read_seconds: elapsed.as_secs(),
        read_nanos: elapsed.subsec_nanos(),
    };
    entry
        .admits(artifact, stamp, SystemTime::now())
        .then_some(entry)
}

fn load(root: &Path, id: &str, manifest_sha256: &str) -> Option<BTreeMap<String, VerifiedFile>> {
    let directory = root.join(DIRECTORY);
    require_directory(&directory).ok()?;
    let bytes = read_bounded_regular(&directory.join(FILE), MAX_RECEIPT_BYTES).ok()?;
    let receipt: Receipt = serde_json::from_slice(&bytes).ok()?;
    if receipt.schema_version != SCHEMA_VERSION
        || receipt.generation != id
        || receipt.manifest_sha256 != manifest_sha256
        || receipt.files.len() > MAX_ARTIFACTS
    {
        return None;
    }
    let mut entries = BTreeMap::new();
    for entry in receipt.files {
        if entries.insert(entry.path.clone(), entry).is_some() {
            return None;
        }
    }
    Some(entries)
}

/// Best effort: no cache write failure changes a successful admission. A
/// private temporary inode plus rename prevents partial reads and never writes
/// through an existing receipt symlink or hard link.
fn persist(root: &Path, id: &str, manifest_sha256: &str, files: Vec<VerifiedFile>) {
    let receipt = Receipt {
        schema_version: SCHEMA_VERSION,
        generation: id.to_owned(),
        manifest_sha256: manifest_sha256.to_owned(),
        files,
    };
    let Ok(bytes) = serde_json::to_vec(&receipt) else {
        return;
    };
    if bytes.len() as u64 > MAX_RECEIPT_BYTES {
        return;
    }
    let write = || -> SearchResult<()> {
        let directory = root.join(DIRECTORY);
        // Quill shares this parent and refuses group-writable directories.
        // Request private permissions even under umask 0002. Leave existing
        // permissions alone so readers can still decline an unsuitable cache.
        match fs::DirBuilder::new().mode(0o700).create(&directory) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error.into()),
        }
        require_directory(&directory)?;
        let mut temporary = tempfile::NamedTempFile::new_in(&directory)?;
        temporary.write_all(&bytes)?;
        // This is disposable read-cache evidence, not a publication barrier.
        // An interrupted cache update is safely absent or falls back to hashing.
        temporary
            .persist(directory.join(FILE))
            .map_err(|error| error.error)?;
        Ok(())
    };
    let _ = write();
}

pub(super) fn record_sealed(
    cx: &Cx,
    root: &Path,
    generation: &Path,
    id: &str,
    manifest_sha256: &str,
    expected: &[Artifact],
) -> SearchResult<()> {
    let mut files = Vec::new();
    for artifact in expected {
        checkpoint(cx)?;
        files.extend(verified_entry(&generation.join(&artifact.path), artifact));
    }
    checkpoint(cx)?;
    persist(root, id, manifest_sha256, files);
    Ok(())
}

/// Keep the structural walk and manifest comparison exactly as strict
/// admission does. Only hashing an expected, stamp-matching file can be skipped.
pub(super) fn admit(
    cx: &Cx,
    root: &Path,
    generation: &Path,
    id: &str,
    manifest_sha256: &str,
    expected: &[Artifact],
    may_write: bool,
) -> SearchResult<()> {
    let receipt = load(root, id, manifest_sha256).unwrap_or_default();
    let expected_by_path: BTreeMap<_, _> = expected
        .iter()
        .map(|artifact| (artifact.path.as_str(), artifact))
        .collect();
    let paths = inventory_paths(cx, generation, true)?;
    let now = SystemTime::now();
    let mut artifacts = Vec::with_capacity(paths.len());
    let mut entries = Vec::with_capacity(paths.len());
    let mut misses = Vec::new();
    // A warm receipt needs only metadata; do not initialize Rayon's global
    // pool in a one-shot process to check a handful of stamps.
    for file in paths {
        checkpoint(cx)?;
        if let Some(expected) = expected_by_path.get(file.relative.as_str())
            && let Some(entry) = receipt.get(&file.relative)
        {
            let stamp = Stamp::of(&open_regular(&file.path)?.metadata()?);
            if entry.admits(expected, stamp, now) {
                artifacts.push(Artifact {
                    path: file.relative,
                    bytes: expected.bytes,
                    sha256: expected.sha256.clone(),
                });
                entries.push(entry.clone());
                continue;
            }
        }
        misses.push(file);
    }
    let outcomes = map_inventory_files(cx, &misses, |file, check| {
        let (bytes, sha256) = hash_file_with_checkpoint(&file.path, check)?;
        let artifact = Artifact {
            path: file.relative.clone(),
            bytes,
            sha256,
        };
        let entry = may_write
            .then(|| verified_entry(&file.path, &artifact))
            .flatten();
        Ok((artifact, entry))
    })?;
    for (artifact, entry) in outcomes {
        artifacts.push(artifact);
        entries.extend(entry);
    }
    artifacts.sort_unstable_by(|left, right| left.path.cmp(&right.path));
    if artifacts != expected {
        return Err(invalid(
            generation,
            "bundle files differ from their sealed inventory",
        ));
    }
    checkpoint(cx)?;
    if may_write && !misses.is_empty() {
        // Hit entries retain their original read time; a partial refresh never
        // extends trust in the files this invocation did not read.
        persist(root, id, manifest_sha256, entries);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::time::Instant;

    use asupersync::test_utils::run_test_with_cx;
    use frankensearch_core::GenerationRootSecurityProfileV1;

    use super::super::{
        COMPLETE_GENERATION_MANIFEST, CompleteGenerationStore, GenerationPublication,
        PublishedGeneration,
    };
    use super::*;

    struct Fixture {
        root: tempfile::TempDir,
        store: CompleteGenerationStore,
        generation: PublishedGeneration,
        expected: Vec<Artifact>,
    }

    impl Fixture {
        fn new(cx: &Cx) -> Self {
            let root = tempfile::tempdir().unwrap();
            let store = CompleteGenerationStore::create(cx, root.path()).unwrap();
            let build = store.begin(cx).unwrap();
            fs::write(build.path().join("first"), b"original").unwrap();
            fs::write(build.path().join("second"), b"retained").unwrap();
            let GenerationPublication::Durable(generation) =
                build.publish(cx, |_, _| Ok(())).unwrap()
            else {
                panic!("fixture publication must be durable");
            };
            let bytes = fs::read(generation.path().join(COMPLETE_GENERATION_MANIFEST)).unwrap();
            let manifest: super::super::BundleManifest = serde_json::from_slice(&bytes).unwrap();
            Self::settle(generation.path(), &manifest.files);
            Self {
                root,
                store,
                generation,
                expected: manifest.files,
            }
        }

        fn settle(root: &Path, files: &[Artifact]) {
            let deadline = Instant::now() + Duration::from_secs(3);
            while files.iter().any(|file| {
                !Stamp::of(&fs::metadata(root.join(&file.path)).unwrap())
                    .settled_before(SystemTime::now())
            }) {
                assert!(Instant::now() < deadline, "fixture timestamps must settle");
                std::thread::sleep(Duration::from_millis(20));
            }
        }

        fn opted(&self) -> CompleteGenerationStore {
            self.store.clone().with_admission_digest_receipts(true)
        }

        fn receipt_path(&self) -> PathBuf {
            self.root.path().join(DIRECTORY).join(FILE)
        }

        fn receipt(&self) -> Receipt {
            serde_json::from_slice(&fs::read(self.receipt_path()).unwrap()).unwrap()
        }

        fn forget(&self) {
            for file in &self.expected {
                let stamp =
                    Stamp::of(&fs::metadata(self.generation.path().join(&file.path)).unwrap());
                digest_memo::forget(&stamp);
            }
        }

        fn memoized(&self, relative: &str) -> bool {
            let stamp = Stamp::of(&fs::metadata(self.generation.path().join(relative)).unwrap());
            digest_memo::recall_verified(&stamp).is_some()
        }

        fn save(&self, receipt: &Receipt) {
            fs::write(self.receipt_path(), serde_json::to_vec(receipt).unwrap()).unwrap();
        }
    }

    #[test]
    fn selected_receipt_hits_do_not_read_or_seed_the_process_memo() {
        run_test_with_cx(|cx| async move {
            let fixture = Fixture::new(&cx);
            assert!(!fixture.root.path().join(DIRECTORY).exists());
            // Minting from an earlier byte read must retain its original time.
            fixture.store.active(&cx).unwrap();
            let stamp = Stamp::of(&fs::metadata(fixture.generation.path().join("first")).unwrap());
            let (_, read_at) = digest_memo::recall_verified(&stamp).unwrap();
            fixture.opted().active(&cx).unwrap();
            let receipt = fixture.receipt();
            let entry = receipt
                .files
                .iter()
                .find(|file| file.path == "first")
                .unwrap();
            assert_eq!(entry.read_at(), Some(read_at));
            let before = fs::read(fixture.receipt_path()).unwrap();
            fixture.forget();
            assert_eq!(
                fixture.opted().active(&cx).unwrap(),
                Some(fixture.generation.clone())
            );
            assert!(!fixture.memoized("first"));
            assert!(!fixture.memoized("second"));
            assert_eq!(fs::read(fixture.receipt_path()).unwrap(), before);

            // Strict selected and explicit retained opens ignore the receipt.
            fixture.store.active(&cx).unwrap();
            assert!(fixture.memoized("first"));
            fixture.forget();
            fixture
                .opted()
                .open_retained(
                    &cx,
                    fixture.generation.id(),
                    fixture.generation.manifest_sha256(),
                )
                .unwrap();
            assert!(fixture.memoized("first"));
        });
    }

    #[test]
    fn admission_receipts_cross_a_real_process_boundary() {
        const CHILD_ROOT: &str = "FSFS_TEST_DIGEST_RECEIPT_CHILD_ROOT";
        if let Some(root) = std::env::var_os(CHILD_ROOT) {
            run_test_with_cx(|cx| async move {
                let root = PathBuf::from(root);
                let receipt: Receipt =
                    serde_json::from_slice(&fs::read(root.join(DIRECTORY).join(FILE)).unwrap())
                        .unwrap();
                let generation_path = root.join("generations").join(&receipt.generation);
                assert_eq!(receipt.files.len(), 2);
                for entry in &receipt.files {
                    let stamp =
                        Stamp::of(&fs::metadata(generation_path.join(&entry.path)).unwrap());
                    assert!(
                        digest_memo::recall_verified(&stamp).is_none(),
                        "new process memo"
                    );
                }
                let store = CompleteGenerationStore::open(&cx, &root)
                    .unwrap()
                    .with_admission_digest_receipts(true);
                let generation = store.active(&cx).unwrap().unwrap();
                assert_eq!(generation.id(), receipt.generation);
                for entry in &receipt.files {
                    assert!(
                        digest_memo::recall_verified(&entry.stamp).is_none(),
                        "receipt hit must not read or seed memo"
                    );
                }
                store
                    .open_retained(&cx, generation.id(), generation.manifest_sha256())
                    .unwrap();
                for entry in &receipt.files {
                    let (sha256, _) = digest_memo::recall_verified(&entry.stamp)
                        .expect("strict byte verification");
                    assert_eq!(ContentHasher::to_hex(&sha256), entry.sha256);
                }
            });
            return;
        }
        run_test_with_cx(|cx| async move {
            let fixture = Fixture::new(&cx);
            fixture.opted().active(&cx).unwrap();
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "generation_store::digest_receipts::tests::admission_receipts_cross_a_real_process_boundary",
                    "--test-threads=1",
                ])
                .env_clear()
                .env(CHILD_ROOT, fixture.root.path())
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains("1 passed;"),
                "receipt child failed: {stdout}\n{}",
                String::from_utf8_lossy(&output.stderr),
            );
        });
    }

    async fn assert_hybrid_receipt_admission(cx: &Cx, root: &Path, enabled: bool) {
        use crate::adapters::live_search::LiveSearchConfig;
        use crate::adapters::live_search_session::LiveSearchRefreshConfig;
        use crate::adapters::retained_live_search::RetainedLiveSearchSession;
        use crate::config::DegradationOverrideMode;
        use crate::{FsfsConfig, FsfsRuntime};

        let before = fs::read(root.join(DIRECTORY).join(FILE)).unwrap();
        let receipt: Receipt = serde_json::from_slice(&before).unwrap();
        assert!(!receipt.files.is_empty());
        for entry in &receipt.files {
            assert!(digest_memo::recall_verified(&entry.stamp).is_none());
        }
        let mut config = FsfsConfig::default();
        config.storage.generation_digest_receipts = enabled;
        config.storage.db_path = "{index_dir}/catalog.sqlite".to_owned();
        config.indexing.offline = true;
        config.pressure.degradation_override = DegradationOverrideMode::ForceLexicalOnly;
        config.search.rerank = false;
        let store = CompleteGenerationStore::open_with_profile(
            cx,
            root,
            GenerationRootSecurityProfileV1::ReadOnlyUnanchored,
        )
        .unwrap();
        let mut session = RetainedLiveSearchSession::new(
            FsfsRuntime::new(config),
            store,
            "alpha",
            LiveSearchConfig::default(),
            LiveSearchRefreshConfig::default(),
        )
        .unwrap();
        let mut frames = Vec::new();
        let count = session
            .poll_with_sink(cx, Instant::now(), &mut |frame| {
                frames.push(frame.clone());
                Ok(())
            })
            .await
            .unwrap();
        assert_eq!(count, 1);
        assert_eq!(frames[0].generation_id, receipt.generation);
        assert_eq!(session.tracker().results()[0].hit.doc_id, "alpha.txt");
        for entry in &receipt.files {
            assert_eq!(
                digest_memo::recall_verified(&entry.stamp).is_some(),
                !enabled,
                "the initial subscription observation must honor receipt policy: {}",
                entry.path,
            );
        }
        assert_eq!(fs::read(root.join(DIRECTORY).join(FILE)).unwrap(), before);
    }

    #[test]
    fn hybrid_subscription_receipts_cross_a_real_process_boundary() {
        use frankensearch_core::{IndexableDocument, LexicalWrite};
        use frankensearch_quill::{QuillConfig, QuillIndex};

        const CHILD_ROOT: &str = "FSFS_TEST_LIVE_RECEIPT_CHILD_ROOT";
        const CHILD_ENABLED: &str = "FSFS_TEST_LIVE_RECEIPT_CHILD_ENABLED";
        if let Some(root) = std::env::var_os(CHILD_ROOT) {
            let enabled = std::env::var(CHILD_ENABLED).unwrap() == "true";
            run_test_with_cx(|cx| async move {
                assert_hybrid_receipt_admission(&cx, &PathBuf::from(root), enabled).await;
            });
            return;
        }
        run_test_with_cx(|cx| async move {
            let root = tempfile::tempdir().unwrap();
            let store = CompleteGenerationStore::create(&cx, root.path()).unwrap();
            let build = store.begin(&cx).unwrap();
            let index = QuillIndex::create(
                &cx,
                &build.path().join("lexical"),
                QuillConfig {
                    deterministic_ingest: true,
                    ..QuillConfig::default()
                },
            )
            .await
            .unwrap();
            LexicalWrite::index_documents(
                &index,
                &cx,
                &[IndexableDocument::new("alpha.txt", "alpha receipt fixture")],
            )
            .await
            .unwrap();
            LexicalWrite::commit(&index, &cx).await.unwrap();
            drop(index);
            let GenerationPublication::Durable(generation) =
                build.publish(&cx, |_, _| Ok(())).unwrap()
            else {
                panic!("fixture publication must be durable");
            };
            let manifest: super::super::BundleManifest = serde_json::from_slice(
                &fs::read(generation.path().join(COMPLETE_GENERATION_MANIFEST)).unwrap(),
            )
            .unwrap();
            Fixture::settle(generation.path(), &manifest.files);
            store
                .with_admission_digest_receipts(true)
                .active(&cx)
                .unwrap();
            let receipt: Receipt =
                serde_json::from_slice(&fs::read(root.path().join(DIRECTORY).join(FILE)).unwrap())
                    .unwrap();
            assert_eq!(receipt.files.len(), manifest.files.len());

            for enabled in [true, false] {
                let output = std::process::Command::new(std::env::current_exe().unwrap())
                    .args([
                        "--exact",
                        "generation_store::digest_receipts::tests::hybrid_subscription_receipts_cross_a_real_process_boundary",
                        "--test-threads=1",
                    ])
                    .env_clear()
                    .env(CHILD_ROOT, root.path())
                    .env(CHILD_ENABLED, enabled.to_string())
                    .output()
                    .unwrap();
                let stdout = String::from_utf8_lossy(&output.stdout);
                assert!(
                    output.status.success() && stdout.contains("1 passed;"),
                    "hybrid receipt child failed with enabled={enabled}: {stdout}\n{}",
                    String::from_utf8_lossy(&output.stderr),
                );
            }
        });
    }

    #[test]
    fn partial_refresh_keeps_unread_entries_original_times() {
        run_test_with_cx(|cx| async move {
            let fixture = Fixture::new(&cx);
            fixture.opted().active(&cx).unwrap();
            let mut receipt = fixture.receipt();
            let original = receipt.files[0].clone();
            receipt.files.truncate(1);
            fixture.save(&receipt);
            fixture.forget();
            fixture.opted().active(&cx).unwrap();
            let refreshed = fixture.receipt();
            assert_eq!(refreshed.files.len(), 2);
            let retained = refreshed
                .files
                .iter()
                .find(|file| file.path == original.path)
                .unwrap();
            assert_eq!(retained.read_at(), original.read_at());
            assert!(!fixture.memoized(&original.path));
            let reread = refreshed
                .files
                .iter()
                .find(|file| file.path != original.path)
                .unwrap();
            assert!(fixture.memoized(&reread.path));
        });
    }

    #[test]
    fn receipt_defects_fall_back_to_bytes() {
        run_test_with_cx(|cx| async move {
            let fixture = Fixture::new(&cx);
            fixture.opted().active(&cx).unwrap();
            let original = fixture.receipt();
            type ReceiptChange = (&'static str, fn(&mut Receipt));
            let cases: &[ReceiptChange] = &[
                ("version", |r| r.schema_version += 1),
                ("generation", |r| r.generation.push('0')),
                ("manifest", |r| r.manifest_sha256 = "0".repeat(64)),
                ("digest", |r| r.files[0].sha256 = "0".repeat(64)),
                ("length", |r| r.files[0].stamp.bytes += 1),
                ("path", |r| r.files[0].path.push_str("-other")),
                ("inode", |r| r.files[0].stamp.inode ^= 1),
                ("device", |r| r.files[0].stamp.device ^= 1),
                ("mtime", |r| r.files[0].stamp.modified.0 -= 1),
                ("ctime", |r| r.files[0].stamp.changed.0 -= 1),
                ("future", |r| r.files[0].read_seconds += 60),
                ("expired", |r| {
                    r.files[0].read_seconds -= TRUST_WINDOW.as_secs() + 1;
                }),
                ("invalid nanos", |r| r.files[0].read_nanos = 1_000_000_000),
                ("duplicate", |r| r.files.push(r.files[0].clone())),
            ];
            for (name, mutate) in cases {
                let mut receipt = original.clone();
                mutate(&mut receipt);
                fixture.save(&receipt);
                fixture.forget();
                fixture.opted().active(&cx).unwrap();
                assert!(fixture.memoized(&original.files[0].path), "{name}");
            }
            for bytes in [b"{".as_slice(), b"null".as_slice()] {
                fs::write(fixture.receipt_path(), bytes).unwrap();
                fixture.forget();
                fixture.opted().active(&cx).unwrap();
                assert!(fixture.memoized("first"));
            }
            fs::OpenOptions::new()
                .write(true)
                .open(fixture.receipt_path())
                .unwrap()
                .set_len(MAX_RECEIPT_BYTES + 1)
                .unwrap();
            fixture.forget();
            fixture.opted().active(&cx).unwrap();
            assert!(fixture.memoized("first"));
        });
    }

    #[test]
    fn metadata_preserving_fault_receipt_cannot_authorize_retention_or_explicit_verification() {
        run_test_with_cx(|cx| async move {
            let fixture = Fixture::new(&cx);
            fixture.opted().active(&cx).unwrap();
            let mut receipt = fixture.receipt();
            fs::write(fixture.generation.path().join("first"), b"corrupt!").unwrap();
            Fixture::settle(fixture.generation.path(), &fixture.expected);
            let entry = receipt
                .files
                .iter_mut()
                .find(|file| file.path == "first")
                .unwrap();
            // Model a device-level change that preserved the recorded stamp:
            // bind the original expected hash to the changed file's metadata.
            // Only explicitly opted selected admission may trust this evidence.
            entry.stamp =
                Stamp::of(&fs::metadata(fixture.generation.path().join("first")).unwrap());
            let read_at = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
            entry.read_seconds = read_at.as_secs();
            entry.read_nanos = read_at.subsec_nanos();
            fixture.save(&receipt);
            fixture.forget();
            let opted = fixture.opted();
            assert!(opted.active(&cx).is_ok());
            assert!(!fixture.memoized("first"));
            assert!(
                opted
                    .open_retained(
                        &cx,
                        fixture.generation.id(),
                        fixture.generation.manifest_sha256(),
                    )
                    .is_err()
            );
            assert!(opted.collect_retained(&cx, 0).is_err());
            assert!(fixture.generation.path().exists());
        });
    }

    #[test]
    fn read_only_handles_and_unusable_cache_directories_keep_their_contracts() {
        run_test_with_cx(|cx| async move {
            let fixture = Fixture::new(&cx);
            let read_only = fixture
                .opted()
                .with_security_profile(GenerationRootSecurityProfileV1::ReadOnlyUnanchored);
            assert!(read_only.active(&cx).is_ok());
            assert!(!fixture.root.path().join(DIRECTORY).exists());
            let external = tempfile::tempdir().unwrap();
            std::os::unix::fs::symlink(external.path(), fixture.root.path().join(DIRECTORY))
                .unwrap();
            fixture.forget();
            assert!(fixture.opted().active(&cx).is_ok());
            assert!(fixture.memoized("first"));
            assert_eq!(fs::read_dir(external.path()).unwrap().count(), 0);
        });
    }

    #[test]
    fn changing_bytes_invalidates_a_receipt_even_when_length_and_mtime_match() {
        run_test_with_cx(|cx| async move {
            let fixture = Fixture::new(&cx);
            fixture.opted().active(&cx).unwrap();
            fixture.forget();
            let path = fixture.generation.path().join("first");
            let modified = fs::metadata(&path).unwrap().modified().unwrap();
            fs::write(&path, b"changed!").unwrap();
            fs::OpenOptions::new()
                .write(true)
                .open(&path)
                .unwrap()
                .set_times(fs::FileTimes::new().set_modified(modified))
                .unwrap();
            assert!(fixture.opted().active(&cx).is_err());
        });
    }

    #[test]
    fn publications_share_one_bounded_receipt_slot() {
        run_test_with_cx(|cx| async move {
            let fixture = Fixture::new(&cx);
            let store = fixture.opted();
            store.active(&cx).unwrap();
            for value in [b"next-a", b"next-b", b"next-c"] {
                let build = store.begin(&cx).unwrap();
                fs::write(build.path().join("next"), value).unwrap();
                let GenerationPublication::Durable(generation) =
                    build.publish(&cx, |_, _| Ok(())).unwrap()
                else {
                    panic!("fixture publication must be durable");
                };
                assert_eq!(fixture.receipt().generation, generation.id());
                assert_eq!(
                    fs::read_dir(fixture.root.path().join(DIRECTORY))
                        .unwrap()
                        .count(),
                    1
                );
                // A read-only handle can use a populated cache without changing
                // its bytes, and historical verification still reads normally.
                let before = fs::read(fixture.receipt_path()).unwrap();
                store
                    .clone()
                    .with_security_profile(GenerationRootSecurityProfileV1::ReadOnlyUnanchored)
                    .active(&cx)
                    .unwrap();
                assert_eq!(fs::read(fixture.receipt_path()).unwrap(), before);
            }
        });
    }

    #[test]
    fn receipt_window_is_bounded_by_actual_read_time() {
        let stamp = Stamp {
            device: 1,
            inode: 2,
            bytes: 3,
            modified: (1, 0),
            changed: (1, 0),
        };
        let expected = Artifact {
            path: "a".into(),
            bytes: 3,
            sha256: "a".repeat(64),
        };
        let entry = VerifiedFile {
            path: expected.path.clone(),
            sha256: expected.sha256.clone(),
            stamp,
            read_seconds: 100,
            read_nanos: 123,
        };
        let read_at = entry.read_at().unwrap();
        assert!(entry.admits(&expected, stamp, read_at + TRUST_WINDOW));
        assert!(!entry.admits(
            &expected,
            stamp,
            read_at + TRUST_WINDOW + Duration::from_nanos(1)
        ));
        assert!(!entry.admits(&expected, stamp, read_at - Duration::from_nanos(1)));
    }
}
