//! Explicitly selected, artifact-pinned native `Model2Vec` producers.
//!
//! Registration is not qualification: the caller supplies a previously measured
//! certificate, and loading verifies the real tokenizer/matrix execution before
//! exposing an embedder. This never invents a certificate from the loaded model.

use std::fmt;
use std::path::Path;
use std::sync::{Arc, PoisonError};

use frankensearch_core::generation::{EmbeddingIdentityBundleV1, GoldenVectorCertificateV1};
use frankensearch_core::{SearchError, SearchResult};

use crate::model_manifest::{
    MODEL_CONFORMANCE_TEXTS_V1, ModelArtifactManifestV1, ModelManifest, ModelTier,
    VerifiedModelArtifactsV1,
};

use super::{
    Model2VecEmbedder, REQUIRED_FILES, SharedModelKey, canonical_model_dir, shared_model_cache,
    validate_registered_execution_contract,
};

/// One explicitly selected native `Model2Vec` model and its qualified certificate.
///
/// A registration owns both manifests so download selection, byte verification,
/// model identity, dimension, and producer qualification cannot drift apart.
/// Execution semantics are generated from this build's native `Model2Vec` adapter,
/// not accepted as caller-supplied backend names or implementation revisions.
///
/// The caller is responsible for selecting trustworthy, immutable artifact pins
/// and an independently qualified certificate for those artifacts. Construction
/// checks the registration; it does not download, load, or qualify the model.
/// [`Model2VecEmbedder::load_registered`] checks the actual output bits.
#[derive(Clone)]
pub struct RegisteredModel2Vec {
    download_manifest: ModelManifest,
    artifact_manifest: ModelArtifactManifestV1,
}

impl fmt::Debug for RegisteredModel2Vec {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RegisteredModel2Vec")
            .field("dimension", &self.artifact_manifest.dimension)
            .finish_non_exhaustive()
    }
}

impl RegisteredModel2Vec {
    /// Register a pinned model using this build's native execution contract.
    ///
    /// The bundle must contain exactly `model.safetensors` and `tokenizer.json`,
    /// have a fixed dimension and fast-tier assignment, and pin every artifact's
    /// size and SHA-256 at an immutable upstream revision. The certificate must
    /// describe the unchanged, ordered [`MODEL_CONFORMANCE_TEXTS_V1`] corpus.
    /// The vectors' digest is supplied by the caller, never learned at load time.
    ///
    /// # Errors
    ///
    /// Returns `InvalidConfig` for incomplete pins, an unsupported artifact
    /// layout, or a certificate with the wrong corpus, count, or dimension.
    pub fn new(
        download_manifest: ModelManifest,
        provider: &str,
        golden_vectors: GoldenVectorCertificateV1,
    ) -> SearchResult<Self> {
        if download_manifest.tier != Some(ModelTier::Fast) {
            return Err(registration_error(
                "the native Model2Vec registration must serve the fast tier",
            ));
        }
        if download_manifest.files.len() != REQUIRED_FILES.len()
            || !REQUIRED_FILES.iter().all(|required| {
                download_manifest
                    .files
                    .iter()
                    .any(|file| file.name == *required)
            })
        {
            return Err(registration_error(
                "the native Model2Vec bundle must contain exactly model.safetensors and tokenizer.json",
            ));
        }

        // Reuse the implemented adapter contract, not Potion's artifact/space
        // identity. Each selected model supplies its own pins and certificate.
        let mut execution = ModelArtifactManifestV1::potion_128m_native()?.execution;
        if golden_vectors.corpus_sha256 != execution.golden_vectors.corpus_sha256
            || golden_vectors.vector_count != execution.golden_vectors.vector_count
        {
            return Err(registration_error(
                "the certificate must bind the ordered native Model2Vec conformance corpus",
            ));
        }
        execution.golden_vectors = golden_vectors;
        let artifact_manifest = ModelArtifactManifestV1::from_download_manifest(
            &download_manifest,
            provider,
            execution,
        )?;
        Ok(Self {
            download_manifest,
            artifact_manifest,
        })
    }

    /// Select the existing multilingual Potion model without changing its identity.
    ///
    /// # Errors
    ///
    /// Returns `InvalidConfig` if the built-in pinned registration is inconsistent.
    pub fn potion_128m() -> SearchResult<Self> {
        Ok(Self {
            download_manifest: ModelManifest::potion_128m(),
            artifact_manifest: ModelArtifactManifestV1::potion_128m_native()?,
        })
    }

    /// Select the pinned English `potion-base-8M` model (GH #50): 256-d, a
    /// 30 MB matrix, and the V2 preprocessing that drops the `WordPiece`
    /// unknown token exactly as reference `model2vec` does. A distinct space.
    ///
    /// # Errors
    ///
    /// Returns `InvalidConfig` if the built-in pinned registration is inconsistent.
    pub fn potion_base_8m() -> SearchResult<Self> {
        Ok(Self {
            download_manifest: ModelManifest::potion_base_8m(),
            artifact_manifest: ModelArtifactManifestV1::potion_base_8m_native()?,
        })
    }

    /// Select the pinned English `potion-base-32M` model (GH #50): 512-d, a
    /// 129 MB matrix, V2 preprocessing. A distinct space.
    ///
    /// # Errors
    ///
    /// Returns `InvalidConfig` if the built-in pinned registration is inconsistent.
    pub fn potion_base_32m() -> SearchResult<Self> {
        Ok(Self {
            download_manifest: ModelManifest::potion_base_32m(),
            artifact_manifest: ModelArtifactManifestV1::potion_base_32m_native()?,
        })
    }

    /// Select the pinned multilingual `blink-multilingual-64M` model (GH #79):
    /// 256-d, 256 MB matrix, 250k `WordPiece` vocabulary (100+ languages), V2
    /// preprocessing that drops `[UNK]` before pooling. A distinct space from
    /// `potion-multilingual-128M`.
    ///
    /// # Errors
    ///
    /// Returns `InvalidConfig` if the built-in pinned registration is inconsistent.
    pub fn blink_multilingual_64m() -> SearchResult<Self> {
        Ok(Self {
            download_manifest: ModelManifest::blink_multilingual_64m(),
            artifact_manifest: ModelArtifactManifestV1::blink_multilingual_64m_native()?,
        })
    }

    /// Download-manifest ids of the built-in registrations, default first.
    pub const BUILTIN_IDS: [&'static str; 4] = [
        "potion-multilingual-128m",
        "potion-base-8m",
        "potion-base-32m",
        "blink-multilingual-64m",
    ];

    /// Look up a built-in registration by download-manifest id, ignoring ASCII
    /// case (so the install-directory spelling `potion-base-8M` or
    /// `blink-multilingual-64M` also matches). `None` for any other name:
    /// callers must refuse it rather than fall back to the default model, since
    /// every registration is a distinct space.
    #[must_use]
    pub fn builtin(name: &str) -> Option<SearchResult<Self>> {
        let name = name.trim();
        if name.eq_ignore_ascii_case(Self::BUILTIN_IDS[0]) {
            Some(Self::potion_128m())
        } else if name.eq_ignore_ascii_case(Self::BUILTIN_IDS[1]) {
            Some(Self::potion_base_8m())
        } else if name.eq_ignore_ascii_case(Self::BUILTIN_IDS[2]) {
            Some(Self::potion_base_32m())
        } else if name.eq_ignore_ascii_case(Self::BUILTIN_IDS[3]) {
            Some(Self::blink_multilingual_64m())
        } else {
            None
        }
    }

    /// Operational model identifier; compatibility still requires the full identity.
    #[must_use]
    pub fn id(&self) -> &str {
        &self.artifact_manifest.logical_model_id
    }

    /// Output dimension declared by the selected artifact and execution contract.
    #[must_use]
    pub const fn dimension(&self) -> u32 {
        self.artifact_manifest.dimension
    }

    /// Exact download manifest to pass to the existing consent-aware downloader.
    #[must_use]
    pub const fn download_manifest(&self) -> &ModelManifest {
        &self.download_manifest
    }

    /// Frozen artifact/execution registration used for admission and identity.
    #[must_use]
    pub const fn artifact_manifest(&self) -> &ModelArtifactManifestV1 {
        &self.artifact_manifest
    }

    /// Verify the installed artifacts and derive their complete producer identity
    /// without constructing a tokenizer or loading the embedding matrix.
    ///
    /// A valid manifest-bound receipt avoids rehashing unchanged files. Missing,
    /// changed, or unexpected artifacts still fail verification. This admits the
    /// registered identity for replaying existing results; it does not qualify a
    /// new executable model. The loading APIs also check the matrix, tokenizer,
    /// and exact golden-vector certificate before returning an embedder.
    /// Replay callers must match the complete identity to their stored producer
    /// and recheck availability before publishing results.
    ///
    /// # Errors
    ///
    /// Returns an artifact-verification or native execution-contract error.
    pub fn verify_identity(&self, model_dir: &Path) -> SearchResult<EmbeddingIdentityBundleV1> {
        // This runs on EVERY load, including a shared-cache hit. A fingerprint
        // key alone cannot detect files replaced under an already-resident model.
        let verified = self
            .artifact_manifest
            .verify_dir_cached(&self.download_manifest, model_dir)?;
        verified_native_identity(&verified)
    }

    /// Verify the producer and retain artifact evidence for repeated replay checks.
    ///
    /// The returned proof remains observational: it never creates or repairs a
    /// persistent receipt. Call [`VerifiedModelArtifactsV1::revalidate`] before
    /// each replay boundary, using this registration's download manifest.
    ///
    /// # Errors
    ///
    /// Returns an artifact-verification, verification-race, or native
    /// execution-contract error.
    pub fn verify_identity_for_replay(
        &self,
        model_dir: &Path,
    ) -> SearchResult<(EmbeddingIdentityBundleV1, VerifiedModelArtifactsV1)> {
        let verified = self
            .artifact_manifest
            .verify_dir_cached_for_replay(&self.download_manifest, model_dir)?;
        let identity = verified_native_identity(&verified)?;
        Ok((identity, verified))
    }

    fn verify_execution(&self, embedder: &Model2VecEmbedder) -> SearchResult<()> {
        if embedder.tokenizer.get_padding().is_some() {
            return Err(registration_error(
                "the native Model2Vec execution contract does not permit tokenizer padding",
            ));
        }
        let probe = embedder.embed_batch_sync(&MODEL_CONFORMANCE_TEXTS_V1)?;
        self.artifact_manifest
            .execution
            .golden_vectors
            .verify_exact_f32(&MODEL_CONFORMANCE_TEXTS_V1, &probe)
            .map_err(|_| SearchError::ModelLoadFailed {
                path: embedder.model_dir.clone(),
                source: "native Model2Vec execution does not match the selected producer certificate; use a qualified model/runtime registration before rebuilding the index"
                    .into(),
            })
    }

    fn load_admitted(
        &self,
        model_dir: &Path,
        identity: EmbeddingIdentityBundleV1,
    ) -> SearchResult<Model2VecEmbedder> {
        let embedder = Model2VecEmbedder::load_preverified(model_dir, self.id(), identity)?;
        self.verify_execution(&embedder)?;
        // Recheck admission before publication as well: a detected source
        // mutation during loading must not leave an instance in the cache.
        self.verify_identity(model_dir)?;
        Ok(embedder)
    }
}

impl Model2VecEmbedder {
    /// Load an explicitly selected, pinned native `Model2Vec` model.
    ///
    /// Unlike [`Self::load_with_name`], the registration chooses the actual artifacts,
    /// space, dimension, and producer rather than changing a display name.
    /// This reuses the bounded single-matrix loader and checks the selected
    /// producer's exact certificate before returning. No download is implicit.
    ///
    /// # Errors
    ///
    /// Returns an artifact-admission, tokenizer, matrix-shape, or producer
    /// qualification error. Failed qualification never returns an embedder.
    pub fn load_registered(
        model_dir: impl AsRef<Path>,
        registration: &RegisteredModel2Vec,
    ) -> SearchResult<Self> {
        let model_dir = model_dir.as_ref();
        let identity = registration.verify_identity(model_dir)?;
        registration.load_admitted(model_dir, identity)
    }

    /// Load a selected model with process-wide, weak-reference sharing.
    ///
    /// Every call re-admits the selected files before cache lookup. The complete
    /// identity is part of the key, so equal names or dimensions cannot mix two
    /// models. Construction and qualification share the existing single-flight
    /// lock; an unqualified instance is never inserted into the cache.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::load_registered`], including when an
    /// artifact changes while an older instance is still resident.
    #[allow(clippy::significant_drop_tightening)]
    pub fn load_shared_registered(
        model_dir: impl AsRef<Path>,
        registration: &RegisteredModel2Vec,
    ) -> SearchResult<Arc<Self>> {
        let model_dir = model_dir.as_ref();
        let identity = registration.verify_identity(model_dir)?;
        let key = SharedModelKey {
            dir: canonical_model_dir(model_dir),
            name: registration.id().to_owned(),
            identity: identity.fingerprint(),
        };
        let mut cache = shared_model_cache()
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(existing) = cache.get(&key).and_then(std::sync::Weak::upgrade) {
            // The legacy built-in loader shares this cache. Therefore even a
            // cache hit must prove the selected certificate, not assume that a
            // prior constructor executed it merely because the identity agrees.
            registration.verify_execution(&existing)?;
            registration.verify_identity(model_dir)?;
            return Ok(existing);
        }
        let embedder = Arc::new(registration.load_admitted(model_dir, identity)?);
        cache.retain(|_, weak| weak.strong_count() > 0);
        cache.insert(key, Arc::downgrade(&embedder));
        Ok(embedder)
    }
}

fn verified_native_identity(
    verified: &VerifiedModelArtifactsV1,
) -> SearchResult<EmbeddingIdentityBundleV1> {
    let identity = verified.identity_bundle(
        frankensearch_core::generation::QuantizationFormat::F32,
        "in-memory-f32-v1",
    )?;
    validate_registered_execution_contract(&identity)?;
    Ok(identity)
}

fn registration_error(reason: &str) -> SearchError {
    SearchError::InvalidConfig {
        field: "model2vec.registration".to_owned(),
        value: "invalid".to_owned(),
        reason: reason.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::sync::Barrier;

    use frankensearch_core::traits::Embedder;
    use sha2::{Digest, Sha256};

    use crate::model_manifest::{ModelFile, is_verification_cached, verify_dir_and_record};

    use super::*;

    const PROVIDER: &str = "registered-model2vec-fixture";

    fn sha256_hex(bytes: &[u8]) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut encoded = String::with_capacity(64);
        for &byte in &Sha256::digest(bytes) {
            encoded.push(char::from(HEX[usize::from(byte >> 4)]));
            encoded.push(char::from(HEX[usize::from(byte & 15)]));
        }
        encoded
    }

    // These are artifact-admission fixtures, not evidence that any upstream
    // model is qualified. Their expected vectors are analytical unit vectors,
    // independent of the loader or embedding implementation being exercised.
    fn fixture(id: &str, dimension: u32, axis: usize) -> (tempfile::TempDir, RegisteredModel2Vec) {
        let dir = tempfile::tempdir().unwrap();
        let tokenizer = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": {"type": "Lowercase"},
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": {"[UNK]": 0, "hello": 1, "world": 2},
                "unk_token": "[UNK]"
            }
        });
        fs::write(
            dir.path().join("tokenizer.json"),
            serde_json::to_vec(&tokenizer).unwrap(),
        )
        .unwrap();

        let width = usize::try_from(dimension).unwrap();
        let mut unit = vec![0.0_f32; width];
        unit[axis] = 1.0;
        let values = unit.repeat(3);
        let data = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        let mut header = serde_json::to_vec(&serde_json::json!({
            "embeddings": {
                "dtype": "F32",
                "shape": [3, width],
                "data_offsets": [0, data.len()]
            }
        }))
        .unwrap();
        while header.len() % 8 != 0 {
            header.push(b' ');
        }
        let mut weights = u64::try_from(header.len()).unwrap().to_le_bytes().to_vec();
        weights.extend_from_slice(&header);
        weights.extend_from_slice(&data);
        fs::write(dir.path().join("model.safetensors"), weights).unwrap();

        let files = REQUIRED_FILES
            .iter()
            .map(|name| {
                let bytes = fs::read(dir.path().join(name)).unwrap();
                ModelFile {
                    name: (*name).to_owned(),
                    sha256: sha256_hex(&bytes),
                    size: u64::try_from(bytes.len()).unwrap(),
                    url: None,
                }
            })
            .collect::<Vec<_>>();
        let download_manifest = ModelManifest {
            id: id.to_owned(),
            version: "1".to_owned(),
            display_name: None,
            description: None,
            repo: "fixtures/registered-model2vec".to_owned(),
            revision: "a".repeat(40),
            download_size_bytes: files.iter().map(|file| file.size).sum(),
            files,
            license: "MIT".to_owned(),
            dimension: Some(dimension),
            tier: Some(ModelTier::Fast),
        };
        let expected = vec![unit; MODEL_CONFORMANCE_TEXTS_V1.len()];
        let certificate =
            GoldenVectorCertificateV1::from_exact_f32(&MODEL_CONFORMANCE_TEXTS_V1, &expected)
                .unwrap();
        let registration = RegisteredModel2Vec::new(download_manifest, PROVIDER, certificate)
            .expect("fully pinned analytical fixture");
        (dir, registration)
    }

    fn certificate(registration: &RegisteredModel2Vec) -> GoldenVectorCertificateV1 {
        registration
            .artifact_manifest
            .execution
            .golden_vectors
            .clone()
    }

    #[test]
    fn builtin_registration_preserves_the_existing_frozen_identity() {
        let selected = RegisteredModel2Vec::potion_128m().unwrap();
        assert_eq!(selected.download_manifest(), &ModelManifest::potion_128m());
        assert_eq!(
            selected.artifact_manifest(),
            &ModelArtifactManifestV1::potion_128m_native().unwrap()
        );
        // The registration id is the frozen logical model id (the lowercase
        // manifest id), not the legacy display name DEFAULT_MODEL_NAME; fsfs
        // matches stored generation ids case-insensitively.
        assert_eq!(selected.id(), "potion-multilingual-128m");
        assert!(
            selected
                .id()
                .eq_ignore_ascii_case(super::super::DEFAULT_MODEL_NAME)
        );
        assert_eq!(selected.dimension(), 256);
    }

    #[test]
    fn verified_identity_never_loads_weights_and_matches_the_executable_producer() {
        let (dir, selected) = fixture("identity-only", 2, 0);
        let canonical = canonical_model_dir(dir.path());
        let loads = || super::super::model2vec_full_loads_for(&canonical);

        let identity = selected.verify_identity(dir.path()).unwrap();
        assert_eq!(
            loads(),
            0,
            "full artifact hashing must not initialize a model"
        );
        assert!(!dir.path().join(".verified").exists());

        verify_dir_and_record(selected.download_manifest(), dir.path()).unwrap();
        assert!(is_verification_cached(
            selected.download_manifest(),
            dir.path()
        ));
        for _ in 0..3 {
            assert_eq!(selected.verify_identity(dir.path()).unwrap(), identity);
        }
        let (replay_identity, artifacts) = selected.verify_identity_for_replay(dir.path()).unwrap();
        assert_eq!(replay_identity, identity);
        artifacts
            .revalidate(selected.download_manifest(), dir.path())
            .unwrap();
        assert_eq!(loads(), 0, "receipt-backed admission must not load weights");

        // A malformed receipt is not authority. Rehash intact artifacts rather
        // than denying a valid producer or initializing an execution backend.
        fs::write(dir.path().join(".verified"), b"malformed receipt").unwrap();
        assert_eq!(selected.verify_identity(dir.path()).unwrap(), identity);
        assert_eq!(loads(), 0);
        assert_eq!(
            fs::read(dir.path().join(".verified")).unwrap(),
            b"malformed receipt"
        );

        let loaded = Model2VecEmbedder::load_registered(dir.path(), &selected).unwrap();
        assert_eq!(loads(), 1, "the load counter needs a real positive control");
        assert_eq!(loaded.identity().unwrap(), &identity);
    }

    #[test]
    fn verified_identity_refuses_mutated_missing_and_unregistered_artifacts() {
        let (dir, selected) = fixture("identity-integrity", 2, 0);
        let backup = tempfile::tempdir().unwrap();
        let original_identity = selected.verify_identity(dir.path()).unwrap();
        for name in REQUIRED_FILES {
            verify_dir_and_record(selected.download_manifest(), dir.path()).unwrap();
            let path = dir.path().join(name);
            let original = fs::read(&path).unwrap();
            let mut changed = original.clone();
            *changed.last_mut().unwrap() ^= 1;
            fs::write(&path, changed).unwrap();
            assert!(!is_verification_cached(
                selected.download_manifest(),
                dir.path()
            ));
            assert!(matches!(
                selected.verify_identity(dir.path()),
                Err(SearchError::ModelLoadFailed { .. })
            ));
            fs::write(&path, original).unwrap();
            assert_eq!(
                selected.verify_identity(dir.path()).unwrap(),
                original_identity
            );

            verify_dir_and_record(selected.download_manifest(), dir.path()).unwrap();
            let saved = backup.path().join(name);
            fs::rename(&path, &saved).unwrap();
            assert!(matches!(
                selected.verify_identity(dir.path()),
                Err(SearchError::ModelNotFound { .. })
            ));
            fs::rename(saved, path).unwrap();
        }

        verify_dir_and_record(selected.download_manifest(), dir.path()).unwrap();
        fs::write(dir.path().join("model.onnx"), b"unexpected producer").unwrap();
        assert!(matches!(
            selected.verify_identity(dir.path()),
            Err(SearchError::InvalidConfig { .. })
        ));
        fs::rename(
            dir.path().join("model.onnx"),
            backup.path().join("model.onnx"),
        )
        .unwrap();
        assert_eq!(
            selected.verify_identity(dir.path()).unwrap(),
            original_identity
        );
        assert_eq!(
            super::super::model2vec_full_loads_for(&canonical_model_dir(dir.path())),
            0,
            "availability and integrity checks must not load the matrix"
        );
    }

    #[test]
    fn selected_models_load_their_own_dimensions_values_and_identities() {
        for (dimension, axis) in [(2, 0), (3, 2), (8, 5)] {
            let (dir, selected) = fixture("selected-model", dimension, axis);
            let embedder = Model2VecEmbedder::load_registered(dir.path(), &selected).unwrap();
            assert_eq!(embedder.id(), selected.id());
            assert_eq!(embedder.dimension(), usize::try_from(dimension).unwrap());
            let values = embedder.embed_sync("hello world").unwrap();
            for (index, value) in values.iter().enumerate() {
                let expected = if index == axis { 1.0_f32 } else { 0.0_f32 };
                assert_eq!(value.to_bits(), expected.to_bits());
            }
            assert!(
                embedder
                    .embed_sync("")
                    .unwrap()
                    .iter()
                    .all(|value| *value == 0.0)
            );
            let expected_identity = selected.verify_identity(dir.path()).unwrap();
            assert_eq!(embedder.identity().unwrap(), &expected_identity);
            assert_eq!(expected_identity.space.logical_model_id, "selected-model");
            assert_eq!(expected_identity.producer.backend, "model2vec-native");
        }
    }

    #[test]
    fn shared_selected_model_reuses_the_qualified_instance() {
        let (dir, selected) = fixture("shared-selected", 2, 0);
        let first = Model2VecEmbedder::load_shared_registered(dir.path(), &selected).unwrap();
        let second = Model2VecEmbedder::load_shared_registered(dir.path(), &selected).unwrap();
        assert!(Arc::ptr_eq(&first, &second));
    }

    #[test]
    fn padding_cannot_masquerade_as_the_native_no_padding_contract() {
        let (dir, selected) = fixture("padding-control", 2, 0);
        let mut embedder = Model2VecEmbedder::load_registered(dir.path(), &selected).unwrap();
        embedder
            .tokenizer
            .with_padding(Some(tokenizers::PaddingParams::default()));
        assert!(selected.verify_execution(&embedder).is_err());
    }

    #[test]
    fn same_directory_name_and_dimension_cannot_mix_two_producers() {
        let (dir, first_registration) = fixture("same-name", 2, 0);
        let (other_dir, second_registration) = fixture("same-name", 2, 1);
        let first =
            Model2VecEmbedder::load_shared_registered(dir.path(), &first_registration).unwrap();
        let second_bytes = fs::read(other_dir.path().join("model.safetensors")).unwrap();
        fs::write(dir.path().join("model.safetensors"), second_bytes).unwrap();
        let second =
            Model2VecEmbedder::load_shared_registered(dir.path(), &second_registration).unwrap();
        assert!(!Arc::ptr_eq(&first, &second));
        assert_ne!(first.identity().unwrap(), second.identity().unwrap());
        assert_eq!(first.embed_sync("hello").unwrap(), vec![1.0, 0.0]);
        assert_eq!(second.embed_sync("hello").unwrap(), vec![0.0, 1.0]);
        assert!(
            Model2VecEmbedder::load_shared_registered(dir.path(), &first_registration).is_err()
        );
    }

    #[test]
    fn mutated_artifacts_are_rejected_before_a_resident_cache_hit() {
        let (dir, selected) = fixture("mutation-control", 2, 0);
        let resident = Model2VecEmbedder::load_shared_registered(dir.path(), &selected).unwrap();
        for name in REQUIRED_FILES {
            let path = dir.path().join(name);
            let original = fs::read(&path).unwrap();
            let mut changed = original.clone();
            let last = changed.last_mut().unwrap();
            *last ^= 1;
            fs::write(&path, changed).unwrap();
            assert!(Model2VecEmbedder::load_shared_registered(dir.path(), &selected).is_err());
            // A failed new admission does not mutate an already-owned instance.
            assert_eq!(resident.embed_sync("hello").unwrap(), vec![1.0, 0.0]);
            fs::write(&path, original).unwrap();
            let restored =
                Model2VecEmbedder::load_shared_registered(dir.path(), &selected).unwrap();
            assert!(Arc::ptr_eq(&resident, &restored));
        }
    }

    #[test]
    fn wrong_certificate_is_rejected_and_never_published_to_shared_cache() {
        let (dir, selected) = fixture("certificate-control", 2, 0);
        let mut wrong_certificate = certificate(&selected);
        wrong_certificate.vectors_sha256 = "0".repeat(64);
        let wrong = RegisteredModel2Vec::new(
            selected.download_manifest().clone(),
            PROVIDER,
            wrong_certificate,
        )
        .unwrap();
        let error = Model2VecEmbedder::load_shared_registered(dir.path(), &wrong).unwrap_err();
        assert!(matches!(error, SearchError::ModelLoadFailed { .. }));
        let key = SharedModelKey {
            dir: canonical_model_dir(dir.path()),
            name: wrong.id().to_owned(),
            identity: wrong.verify_identity(dir.path()).unwrap().fingerprint(),
        };
        assert!(!shared_model_cache().lock().unwrap().contains_key(&key));
        let valid = Model2VecEmbedder::load_shared_registered(dir.path(), &selected).unwrap();
        assert_eq!(valid.embed_sync("world").unwrap(), vec![1.0, 0.0]);
        assert!(Model2VecEmbedder::load_registered(dir.path(), &wrong).is_err());
    }

    #[test]
    fn a_legacy_cache_entry_does_not_bypass_selected_execution_qualification() {
        let (dir, selected) = fixture("legacy-cache-control", 2, 0);
        let mut wrong_certificate = certificate(&selected);
        wrong_certificate.vectors_sha256 = "0".repeat(64);
        let wrong = RegisteredModel2Vec::new(
            selected.download_manifest().clone(),
            PROVIDER,
            wrong_certificate,
        )
        .unwrap();
        // Model the existing legacy constructor: byte-admitted but without the
        // selected-registration execution probe. This is not a new public bypass.
        let identity = wrong.verify_identity(dir.path()).unwrap();
        let legacy =
            Model2VecEmbedder::load_shared_preverified(dir.path(), wrong.id(), identity).unwrap();
        assert_eq!(legacy.embed_sync("hello").unwrap(), vec![1.0, 0.0]);
        assert!(Model2VecEmbedder::load_shared_registered(dir.path(), &wrong).is_err());
    }

    #[test]
    fn selected_shape_is_not_relabelled_to_fit_the_actual_tensor() {
        let (dir, selected) = fixture("shape-control", 2, 0);
        let mut download = selected.download_manifest().clone();
        download.dimension = Some(3);
        let expected = vec![vec![1.0, 0.0, 0.0]; MODEL_CONFORMANCE_TEXTS_V1.len()];
        let wrong_shape = RegisteredModel2Vec::new(
            download,
            PROVIDER,
            GoldenVectorCertificateV1::from_exact_f32(&MODEL_CONFORMANCE_TEXTS_V1, &expected)
                .unwrap(),
        )
        .unwrap();
        assert!(Model2VecEmbedder::load_registered(dir.path(), &wrong_shape).is_err());
    }

    #[test]
    fn registration_rejects_unpinned_artifacts_and_unsupported_layouts() {
        let (_dir, selected) = fixture("pin-control", 2, 0);
        for case in 0..5 {
            let mut download = selected.download_manifest().clone();
            match case {
                0 => download.revision = "main".to_owned(),
                1 => download.files[0].sha256 = "PLACEHOLDER_VERIFY_AFTER_DOWNLOAD".to_owned(),
                2 => download.files[0].size = 0,
                3 => download.files[0].name = "other.safetensors".to_owned(),
                _ => download.tier = Some(ModelTier::Quality),
            }
            assert!(RegisteredModel2Vec::new(download, PROVIDER, certificate(&selected)).is_err());
        }
    }

    #[test]
    fn registration_rejects_foreign_corpus_count_and_dimension() {
        let (_dir, selected) = fixture("corpus-control", 2, 0);
        for case in 0..3 {
            let mut golden = certificate(&selected);
            match case {
                0 => golden.corpus_sha256 = "0".repeat(64),
                1 => golden.vector_count = 3,
                _ => golden.dimension = 3,
            }
            assert!(
                RegisteredModel2Vec::new(selected.download_manifest().clone(), PROVIDER, golden,)
                    .is_err()
            );
        }
    }

    #[test]
    fn concurrent_first_loads_share_one_qualified_owner() {
        let (dir, selected) = fixture("concurrent-selected", 2, 0);
        let barrier = Barrier::new(4);
        let owners = std::thread::scope(|scope| {
            let handles = (0..4)
                .map(|_| {
                    scope.spawn(|| {
                        barrier.wait();
                        Model2VecEmbedder::load_shared_registered(dir.path(), &selected).unwrap()
                    })
                })
                .collect::<Vec<_>>();
            handles
                .into_iter()
                .map(|handle| handle.join().unwrap())
                .collect::<Vec<_>>()
        });
        assert!(owners.iter().all(|owner| Arc::ptr_eq(&owners[0], owner)));
    }

    #[test]
    fn registration_debug_does_not_disclose_artifact_locations() {
        let (_dir, selected) = fixture("debug-control", 2, 0);
        let debug = format!("{selected:?}");
        assert!(debug.contains("dimension"));
        assert!(!debug.contains("fixtures/"));
        assert!(!debug.contains("https://"));
        assert!(!debug.contains(&selected.download_manifest.revision));
    }

    /// `builtin` resolves every built-in id in either spelling and refuses
    /// anything else rather than falling back to the default model.
    #[test]
    fn builtin_lookup_is_exact_and_case_insensitive() {
        for (name, id, dimension) in [
            ("potion-multilingual-128M", "potion-multilingual-128m", 256),
            ("potion-base-8M", "potion-base-8m", 256),
            (" POTION-BASE-32m ", "potion-base-32m", 512),
            ("blink-multilingual-64M", "blink-multilingual-64m", 256),
            (" BLINK-MULTILINGUAL-64m ", "blink-multilingual-64m", 256),
        ] {
            let registration = RegisteredModel2Vec::builtin(name)
                .expect("built-in name")
                .expect("consistent registration");
            assert_eq!(registration.download_manifest().id, id);
            assert_eq!(registration.dimension(), dimension);
        }
        for unknown in [
            "potion",
            "potion-base-2M",
            "blink",
            "blink-64m",
            "minishlab/blink-multilingual-64M",
            "all-minilm-l6-v2",
            "",
        ] {
            assert!(
                RegisteredModel2Vec::builtin(unknown).is_none(),
                "{unknown:?}"
            );
        }
    }

    /// Real-artifact qualification of the pinned potion-base registrations
    /// (GH #50): `load_registered` must accept the pinned bytes, which proves
    /// their exact output certificate; every other built-in registration must
    /// refuse them.
    ///
    /// When `M2V_PYTHON_REFERENCE_JSON` names vectors produced by the
    /// reference Python `model2vec` package (`StaticModel.encode(texts,
    /// max_length=None)`, shape `{"texts": [...], "models": {name: {"vectors":
    /// [...]}}}`), every text must match within 1e-5 per component, including
    /// texts that tokenize to `[UNK]`, which V2 drops exactly as Python does.
    #[test]
    #[ignore = "requires pinned potion-base dirs via POTION_BASE_8M_FIXTURE_DIR and POTION_BASE_32M_FIXTURE_DIR"]
    fn potion_base_registrations_qualify_real_artifacts_and_match_reference() {
        let reference = std::env::var("M2V_PYTHON_REFERENCE_JSON").ok().map(|path| {
            serde_json::from_slice::<serde_json::Value>(
                &fs::read(&path).expect("read Python reference vectors"),
            )
            .expect("parse Python reference vectors")
        });
        for (env, reference_name, registration) in [
            (
                "POTION_BASE_8M_FIXTURE_DIR",
                "potion-base-8M",
                RegisteredModel2Vec::potion_base_8m().unwrap(),
            ),
            (
                "POTION_BASE_32M_FIXTURE_DIR",
                "potion-base-32M",
                RegisteredModel2Vec::potion_base_32m().unwrap(),
            ),
        ] {
            let dir = std::env::var(env).unwrap_or_else(|_| panic!("set {env}"));
            let dir = Path::new(&dir);
            let embedder = Model2VecEmbedder::load_registered(dir, &registration)
                .expect("pinned bytes qualify against the registered certificate");
            assert_eq!(
                u32::try_from(embedder.dimension()).unwrap(),
                registration.dimension()
            );
            for other in RegisteredModel2Vec::BUILTIN_IDS
                .into_iter()
                .filter(|id| *id != registration.download_manifest().id)
            {
                let other = RegisteredModel2Vec::builtin(other).unwrap().unwrap();
                assert!(
                    Model2VecEmbedder::load_registered(dir, &other).is_err(),
                    "{reference_name} bytes must not load as {}",
                    other.download_manifest().id
                );
            }

            let Some(reference) = &reference else {
                continue;
            };
            let unknown = embedder
                .dropped_token_id
                .expect("V2 drops the WordPiece [UNK]");
            let texts = reference["texts"].as_array().expect("reference texts");
            let vectors = reference["models"][reference_name]["vectors"]
                .as_array()
                .expect("reference vectors for this model");
            let mut unknown_bearing = 0_usize;
            for (text, expected) in texts.iter().zip(vectors) {
                let text = text.as_str().expect("reference text");
                let ids = embedder
                    .tokenizer
                    .encode_fast(text, false)
                    .expect("tokenize")
                    .get_ids()
                    .to_vec();
                unknown_bearing += usize::from(ids.contains(&unknown));
                let max_abs = embedder
                    .embed_sync(text)
                    .expect("embed")
                    .iter()
                    .zip(expected.as_array().expect("vector"))
                    .map(|(a, e)| (f64::from(*a) - e.as_f64().expect("f64")).abs())
                    .fold(0.0_f64, f64::max);
                assert!(
                    max_abs < 1e-5,
                    "{reference_name} diverges from Python model2vec on {text:?}: {max_abs:.3e}"
                );
            }
            eprintln!(
                "{reference_name}: {} texts ({unknown_bearing} with [UNK]) match Python model2vec within 1e-5",
                texts.len()
            );
            assert!(
                texts.len() >= 8,
                "the parity comparison must not be vacuous"
            );
            assert!(
                unknown_bearing > 0,
                "the reference must exercise the [UNK] rule"
            );
        }
    }

    /// Synthetic offline qualification of the `blink-multilingual-64M` tokenizer
    /// contract: `WordPiece` with `BertNormalizer` (`strip_accents: false`),
    /// `Sequence([BertPreTokenizer, FixedLength { length: 100 }])`, `truncation`
    /// (`max_length: 8192`), `padding: null`, non-special CJK `added_tokens`,
    /// and V2 `[UNK]` (id 1) dropping before mean pooling and L2 normalization.
    #[test]
    fn synthetic_blink_wordpiece_fixed_length_and_added_tokens_contract() {
        let dir = tempfile::tempdir().unwrap();
        let tokenizer = serde_json::json!({
            "version": "1.0",
            "truncation": {
                "direction": "Right",
                "max_length": 8192,
                "strategy": "LongestFirst",
                "stride": 0
            },
            "padding": null,
            "added_tokens": [
                {"id": 0, "content": "[PAD]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 1, "content": "[UNK]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 5, "content": "一个", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false}
            ],
            "normalizer": {
                "type": "BertNormalizer",
                "clean_text": true,
                "handle_chinese_chars": true,
                "strip_accents": false,
                "lowercase": true
            },
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "BertPreTokenizer"},
                    {"type": "FixedLength", "length": 100}
                ]
            },
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordPiece",
                "unk_token": "[UNK]",
                "continuing_subword_prefix": "##",
                "max_input_chars_per_word": 100,
                "vocab": {
                    "[PAD]": 0,
                    "[UNK]": 1,
                    "hello": 2,
                    "world": 3,
                    "café": 4
                }
            }
        });
        fs::write(
            dir.path().join("tokenizer.json"),
            serde_json::to_vec(&tokenizer).unwrap(),
        )
        .unwrap();

        // 6 rows x 4 dims: row 1 ([UNK]) has huge magnitude on dim 3 so any
        // failure to drop [UNK] under V2 is immediately observable.
        let rows: [[f32; 4]; 6] = [
            [0.0, 0.0, 0.0, 0.0],    // 0: [PAD]
            [0.0, 0.0, 0.0, 1000.0], // 1: [UNK]
            [1.0, 0.0, 0.0, 0.0],    // 2: hello
            [0.0, 1.0, 0.0, 0.0],    // 3: world
            [0.0, 0.0, 1.0, 0.0],    // 4: café
            [0.6, 0.8, 0.0, 0.0],    // 5: added token 一个
        ];
        let mut raw = Vec::with_capacity(6 * 4 * 4);
        for row in rows {
            for value in row {
                raw.extend_from_slice(&value.to_le_bytes());
            }
        }
        let header = serde_json::json!({
            "embeddings": {
                "dtype": "F32",
                "shape": [6, 4],
                "data_offsets": [0, raw.len()]
            }
        })
        .to_string();
        let mut safetensors = Vec::with_capacity(8 + header.len() + raw.len());
        safetensors.extend_from_slice(&(header.len() as u64).to_le_bytes());
        safetensors.extend_from_slice(header.as_bytes());
        safetensors.extend_from_slice(&raw);
        fs::write(dir.path().join("model.safetensors"), &safetensors).unwrap();

        let tok_bytes = fs::read(dir.path().join("tokenizer.json")).unwrap();
        let st_bytes = fs::read(dir.path().join("model.safetensors")).unwrap();
        let download = ModelManifest {
            id: "blink-synthetic-fixture".to_owned(),
            version: "v1".to_owned(),
            display_name: Some("Synthetic Blink Fixture".to_owned()),
            description: Some("Synthetic Blink tokenizer/matrix contract fixture".to_owned()),
            repo: "example/blink-synthetic-fixture".to_owned(),
            revision: "a".repeat(40),
            files: vec![
                ModelFile {
                    name: "tokenizer.json".to_owned(),
                    sha256: sha256_hex(&tok_bytes),
                    size: u64::try_from(tok_bytes.len()).unwrap(),
                    url: Some("https://huggingface.co/example/blink-synthetic-fixture/resolve/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/tokenizer.json".to_owned()),
                },
                ModelFile {
                    name: "model.safetensors".to_owned(),
                    sha256: sha256_hex(&st_bytes),
                    size: u64::try_from(st_bytes.len()).unwrap(),
                    url: Some("https://huggingface.co/example/blink-synthetic-fixture/resolve/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/model.safetensors".to_owned()),
                },
            ],
            license: "MIT".to_owned(),
            dimension: Some(4),
            tier: Some(ModelTier::Fast),
            download_size_bytes: u64::try_from(tok_bytes.len() + st_bytes.len()).unwrap(),
        };
        let mut execution = ModelArtifactManifestV1::blink_multilingual_64m_native()
            .unwrap()
            .execution;
        // Expected conformance vectors under V2 ([UNK] dropped):
        // "hello world" -> mean([1,0,0,0],[0,1,0,0]) normalized -> [1/sqrt(2), 1/sqrt(2), 0, 0]
        // other 3 conformance texts tokenize exclusively to [UNK] -> zero vectors.
        let mut hw = vec![0.5_f32, 0.5, 0.0, 0.0];
        let inv = 1.0_f32 / (0.5_f32 * 0.5 + 0.5 * 0.5).sqrt();
        for v in &mut hw {
            *v *= inv;
        }
        let expected_conformance = vec![hw, vec![0.0; 4], vec![0.0; 4], vec![0.0; 4]];
        execution.golden_vectors = GoldenVectorCertificateV1::from_exact_f32(
            &MODEL_CONFORMANCE_TEXTS_V1,
            &expected_conformance,
        )
        .unwrap();
        let artifact =
            ModelArtifactManifestV1::from_download_manifest(&download, PROVIDER, execution)
                .unwrap();
        let registration = RegisteredModel2Vec {
            download_manifest: download,
            artifact_manifest: artifact,
        };
        let embedder = Model2VecEmbedder::load_registered(dir.path(), &registration)
            .expect("synthetic blink tokenizer/matrix loads under V2");
        assert_eq!(embedder.dropped_token_id, Some(1));

        // 1. Unknown tokens are dropped so [UNK]'s huge row (1000.0 on dim 3) never pollutes output.
        let with_unk = embedder.embed_sync("hello unknown_emoji_🦀").unwrap();
        assert_eq!(with_unk, vec![1.0, 0.0, 0.0, 0.0]);
        // 2. All-[UNK] input yields exact zero vector.
        let only_unk = embedder.embed_sync("🦀🚀🧬").unwrap();
        assert_eq!(only_unk, vec![0.0; 4]);
        // 3. Accented token preserved (`strip_accents: false`).
        let accented = embedder.embed_sync("Café").unwrap();
        assert_eq!(accented, vec![0.0, 0.0, 1.0, 0.0]);
        // 4. Non-special CJK added_token (id 5) resolves cleanly.
        let cjk = embedder.embed_sync("一个").unwrap();
        assert!((cjk[0] - 0.6).abs() < 1e-6 && (cjk[1] - 0.8).abs() < 1e-6);
    }

    /// Real-artifact qualification of `blink-multilingual-64M` (GH #79):
    /// `load_registered` proves the pinned bytes match their exact golden
    /// certificate and every other built-in registration refuses them.
    ///
    /// When `M2V_PYTHON_REFERENCE_JSON` names vectors produced by upstream
    /// Python `model2vec` (`StaticModel.encode(texts, max_length=None)`), every
    /// text (English, French, Japanese, Chinese, Arabic, Thai, and `[UNK]`
    /// probes) must match within 1e-5 per component.
    #[test]
    #[ignore = "requires pinned blink-multilingual-64M dir via BLINK_MULTILINGUAL_64M_FIXTURE_DIR"]
    fn blink_multilingual_64m_qualifies_real_artifacts_and_matches_reference() {
        let dir = std::env::var("BLINK_MULTILINGUAL_64M_FIXTURE_DIR")
            .expect("set BLINK_MULTILINGUAL_64M_FIXTURE_DIR");
        let dir = Path::new(&dir);
        let registration = RegisteredModel2Vec::blink_multilingual_64m().unwrap();

        let embedder = Model2VecEmbedder::load_registered(dir, &registration).expect(
            "pinned blink-multilingual-64M bytes qualify against the registered certificate",
        );
        assert_eq!(embedder.dimension(), 256);
        assert_eq!(embedder.vocab_size(), 250_000);
        assert_eq!(embedder.dropped_token_id, Some(1));

        // Every other built-in registration must refuse blink-multilingual-64M bytes.
        for other in RegisteredModel2Vec::BUILTIN_IDS
            .into_iter()
            .filter(|id| *id != registration.download_manifest().id)
        {
            let other = RegisteredModel2Vec::builtin(other).unwrap().unwrap();
            assert!(
                Model2VecEmbedder::load_registered(dir, &other).is_err(),
                "blink-multilingual-64M bytes must not load as {}",
                other.download_manifest().id
            );
        }

        // Cross-lingual determinism, finite normalized vectors, and similarity ordering.
        let en = embedder
            .embed_sync("semantic search finds related ideas")
            .unwrap();
        let en_repeat = embedder
            .embed_sync("semantic search finds related ideas")
            .unwrap();
        assert_eq!(
            en, en_repeat,
            "embeddings must be bit-for-bit deterministic"
        );
        let fr = embedder
            .embed_sync("La recherche sémantique rapide en français")
            .unwrap();
        let ja = embedder
            .embed_sync("東京で高速な多言語セマンティック検索を実行する")
            .unwrap();
        let zh = embedder
            .embed_sync("一个可以使用的多语言向量搜索系统")
            .unwrap();
        let unrelated = embedder.embed_sync("hello world").unwrap();
        let dot = |a: &[f32], b: &[f32]| -> f32 { a.iter().zip(b).map(|(x, y)| x * y).sum() };
        for v in [&en, &fr, &ja, &zh, &unrelated] {
            assert_eq!(v.len(), 256);
            assert!(v.iter().all(|x| x.is_finite()));
            let norm = dot(v, v).sqrt();
            assert!((norm - 1.0).abs() < 1e-5, "expected unit norm, got {norm}");
        }
        assert!(dot(&en, &fr) > dot(&en, &unrelated));
        assert!(dot(&en, &ja) > dot(&en, &unrelated));
        assert!(dot(&en, &zh) > dot(&en, &unrelated));

        let Some(ref_path) = std::env::var("M2V_PYTHON_REFERENCE_JSON").ok() else {
            return;
        };
        let reference: serde_json::Value =
            serde_json::from_slice(&fs::read(&ref_path).expect("read Python reference vectors"))
                .expect("parse Python reference vectors");
        let unknown = embedder
            .dropped_token_id
            .expect("V2 drops the WordPiece [UNK]");
        let texts = reference["texts"].as_array().expect("reference texts");
        let vectors = reference["models"]["blink-multilingual-64M"]["vectors"]
            .as_array()
            .expect("reference vectors for blink-multilingual-64M");
        let mut unknown_bearing = 0_usize;
        let mut worst_abs = 0.0_f64;
        for (text, expected) in texts.iter().zip(vectors) {
            let text = text.as_str().expect("reference text");
            let ids = embedder
                .tokenizer
                .encode_fast(text, false)
                .expect("tokenize")
                .get_ids()
                .to_vec();
            unknown_bearing += usize::from(ids.contains(&unknown));
            let max_abs = embedder
                .embed_sync(text)
                .expect("embed")
                .iter()
                .zip(expected.as_array().expect("vector"))
                .map(|(a, e)| (f64::from(*a) - e.as_f64().expect("f64")).abs())
                .fold(0.0_f64, f64::max);
            worst_abs = worst_abs.max(max_abs);
            assert!(
                max_abs < 1e-5,
                "blink-multilingual-64M diverges from Python model2vec on {text:?}: {max_abs:.3e}"
            );
        }
        eprintln!(
            "blink-multilingual-64M: {} texts ({unknown_bearing} with [UNK]) match Python model2vec (worst_abs={worst_abs:.3e} < 1e-5)",
            texts.len()
        );
        assert!(texts.len() >= 12);
        assert!(unknown_bearing >= 2);
    }
}
