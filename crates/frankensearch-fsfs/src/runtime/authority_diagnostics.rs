//! Read-only inspection of an explicitly trusted native authority selection.
//!
//! Status admits the exact retained component closure. Doctor additionally
//! decodes every retained source document under an aggregate payload budget.
//! Export serializes that authenticated inventory for a later replacement.
//! Fetch materializes only the stored fields of one exact retained document.
//! Current export and fetch can admit authenticated source independently of
//! vector and ANN availability.
//! Only an explicit doctor model check loads installed producers. These
//! operations never embed user documents, repair artifacts or change selection.

use std::future::Future;
use std::io::{self, Write};
use std::sync::Arc;
use std::time::Instant;

use asupersync::Cx;
use frankensearch::native_ann::builder::NativeBuildRetrieval;
use frankensearch::native_ann::{
    NativeGenerationReceipt, NativeGenerationSnapshot, NativeGenerationTopology,
    NativeSourceWindow, NativeSourceWindowResult,
};
use frankensearch_core::generation::{
    ArtifactGenerationIdentityV1, CommitRange, EmbedderTierTag, FrozenEmbeddingIdentityBundleV1,
    VectorArtifact,
};
use frankensearch_core::{Embedder, SearchError, SearchResult};
use serde::Serialize;

use super::authority_fast_completion::check_retained_build_source;
use super::authority_model_migration::MigrationCheck;
use super::authority_search::{DEFAULT_IMAGE_BYTES, DEFAULT_SOURCE_BYTES};
use super::retained_reuse::{
    NATIVE_INVENTORY_MAX_BYTES, NATIVE_INVENTORY_MAX_DOCUMENTS, encode_native_inventory,
    inventory_export_error,
};
use super::{FsfsRuntime, iso_timestamp_now, retained_search_checkpoint, sha256_digest_hex};
use crate::adapters::format_emitter::{emit_envelope, meta_for_format, with_buffered_output};
use crate::output_schema::OutputEnvelope;
use crate::{CliCommand, OutputFormat};

#[derive(Serialize)]
struct AuthorityComponentDiagnostic {
    role: &'static str,
    bytes: u64,
    sha256: String,
}

#[derive(Serialize)]
struct AuthorityFetch<'a> {
    schema: &'static str,
    source: &'static str,
    generation: ArtifactGenerationIdentityV1,
    authority_sha256: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    selected_history_of_sha256: Option<String>,
    document: NativeSourceWindowResult<'a>,
}

#[derive(Serialize)]
struct AuthorityTierDiagnostic {
    tier: &'static str,
    documents: u64,
    physical_records: u64,
    dimension: u32,
    retrieval: &'static str,
    identity_sha256: String,
    space_sha256: String,
    producer_sha256: String,
    input_sha256: String,
    storage_sha256: String,
}

impl AuthorityTierDiagnostic {
    fn new(
        artifact: &VectorArtifact,
        documents: u64,
        identity: &FrozenEmbeddingIdentityBundleV1,
        retrieval: NativeBuildRetrieval,
    ) -> Self {
        Self {
            tier: match artifact.embedder_tier {
                EmbedderTierTag::Fast => "fast",
                EmbedderTierTag::Quality => "quality",
            },
            documents,
            physical_records: artifact.vector_count,
            dimension: artifact.dimension,
            retrieval: match retrieval {
                NativeBuildRetrieval::Exact => "exact",
                NativeBuildRetrieval::Hnsw { .. } => "native_hnsw",
            },
            identity_sha256: identity.fingerprint.clone(),
            space_sha256: identity.identity.space.fingerprint(),
            producer_sha256: identity.identity.producer.fingerprint(),
            input_sha256: identity.identity.input.fingerprint(),
            storage_sha256: identity.identity.storage.fingerprint(),
        }
    }
}

#[derive(Serialize)]
struct AuthorityDiagnostics {
    schema: &'static str,
    operation: &'static str,
    selection_kind: &'static str,
    topology: &'static str,
    profile: String,
    root_id: [u8; 16],
    generation: ArtifactGenerationIdentityV1,
    authority: Vec<u8>,
    authority_sequence: u64,
    authority_sha256: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    selected_history_of: Option<Vec<u8>>,
    total_documents: u64,
    source_checkpoint: CommitRange,
    tiers: Vec<AuthorityTierDiagnostic>,
    components: Vec<AuthorityComponentDiagnostic>,
    retained_image_bytes: u64,
    image_budget_bytes: usize,
    component_integrity: &'static str,
    source_integrity: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    source_documents_verified: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    source_budget_bytes: Option<usize>,
    model_execution: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    model_check: Option<MigrationCheck>,
}

impl AuthorityDiagnostics {
    fn from_snapshot(
        receipt: &NativeGenerationReceipt,
        snapshot: &NativeGenerationSnapshot,
        command: CliCommand,
        max_image_bytes: usize,
        max_source_bytes: usize,
        source_documents_verified: Option<u64>,
    ) -> SearchResult<Self> {
        let retained = snapshot.retained_snapshot();
        let mut tiers = Vec::with_capacity(snapshot.metadata().vector_artifacts.len());
        for artifact in &snapshot.metadata().vector_artifacts {
            let (identity, retrieval) = if artifact.embedder_tier == receipt.tier {
                (&receipt.identity, snapshot.retrieval_configuration())
            } else {
                (
                    receipt.quality_identity.as_ref().ok_or_else(|| {
                        refused("admitted quality artifact has no independent identity")
                    })?,
                    snapshot.quality_retrieval_configuration().ok_or_else(|| {
                        refused("admitted quality artifact has no independent retrieval policy")
                    })?,
                )
            };
            let documents = match (snapshot.topology(), artifact.embedder_tier) {
                (
                    NativeGenerationTopology::PartialQuality {
                        quality_documents, ..
                    },
                    EmbedderTierTag::Quality,
                ) => quality_documents,
                _ => snapshot.metadata().total_documents,
            };
            tiers.push(AuthorityTierDiagnostic::new(
                artifact, documents, identity, retrieval,
            ));
        }
        let history = retained.selected_history_of();
        Ok(Self {
            schema: "fsfs.native-authority-diagnostics.v1",
            operation: if command == CliCommand::Doctor {
                "doctor"
            } else {
                "status"
            },
            selection_kind: if retained.selected_predecessor_of().is_some() {
                "retained_predecessor"
            } else if history.is_some() {
                "retained_ancestor"
            } else {
                "current"
            },
            topology: receipt.topology_name(),
            profile: receipt.profile.clone(),
            root_id: receipt.root_id,
            generation: receipt.generation,
            authority: snapshot.authority().canonical_bytes().to_vec(),
            authority_sequence: snapshot.authority().sequence,
            authority_sha256: sha256_digest_hex(snapshot.authority().fingerprint()),
            selected_history_of: history.map(|head| head.canonical_bytes().to_vec()),
            total_documents: snapshot.metadata().total_documents,
            source_checkpoint: snapshot.metadata().commit_range.clone(),
            tiers,
            components: retained
                .manifest()
                .components()
                .iter()
                .map(|(role, component)| AuthorityComponentDiagnostic {
                    role: role.as_str(),
                    bytes: component.byte_len,
                    sha256: sha256_digest_hex(component.sha256),
                })
                .collect(),
            retained_image_bytes: retained
                .retained_image_bytes()
                .ok_or_else(|| refused("retained image byte accounting overflowed"))?,
            image_budget_bytes: max_image_bytes,
            component_integrity: "verified",
            source_integrity: if source_documents_verified.is_some() {
                "verified"
            } else {
                "not_decoded"
            },
            source_documents_verified,
            source_budget_bytes: source_documents_verified.map(|_| max_source_bytes),
            model_execution: "not_checked",
            model_check: None,
        })
    }

    fn write_table(&self, writer: &mut impl Write) -> SearchResult<()> {
        writeln!(writer, "Native authority {}", self.operation)?;
        writeln!(
            writer,
            "{} / {}  ·  generation {}  ·  {} documents",
            self.selection_kind, self.topology, self.generation.sequence, self.total_documents,
        )?;
        writeln!(
            writer,
            "Authority {}  {}",
            self.authority_sequence, self.authority_sha256
        )?;
        writeln!(writer, "Profile: {}", self.profile)?;
        writeln!(
            writer,
            "Source checkpoint: {}..{}",
            self.source_checkpoint.low, self.source_checkpoint.high,
        )?;
        for tier in &self.tiers {
            writeln!(
                writer,
                "{} tier: {}/{} documents, {} dimensions, {} ({} physical records)",
                tier.tier,
                tier.documents,
                self.total_documents,
                tier.dimension,
                tier.retrieval,
                tier.physical_records,
            )?;
            writeln!(writer, "  identity {}", tier.identity_sha256)?;
        }
        writeln!(
            writer,
            "Component integrity: verified ({} components, {} retained bytes)",
            self.components.len(),
            self.retained_image_bytes,
        )?;
        match self.source_documents_verified {
            Some(count) => writeln!(
                writer,
                "Retained source integrity: verified ({count} documents)"
            )?,
            None => writeln!(
                writer,
                "Retained source fields: not decoded; use doctor to validate them"
            )?,
        }
        if let Some(check) = &self.model_check {
            writeln!(
                writer,
                "Installed model check only. No document inference or index writes."
            )?;
            check.write_table(writer)?;
        } else {
            writeln!(
                writer,
                "Model availability and numerical execution: not checked"
            )?;
            if self.selected_history_of.is_none() {
                writeln!(
                    writer,
                    "Use doctor --authority-check-models with the current receipt to check for producer changes."
                )?;
            }
        }
        Ok(())
    }
}

fn refused(reason: &str) -> SearchError {
    SearchError::InvalidConfig {
        field: "fsfs.authority.diagnostics".to_owned(),
        value: "refused".to_owned(),
        reason: reason.to_owned(),
    }
}

impl FsfsRuntime {
    #[allow(clippy::future_not_send)]
    pub(super) async fn run_authority_command(&self, cx: &Cx) -> SearchResult<()> {
        self.cli_input.validate_authority_selection()?;
        match self.cli_input.command {
            CliCommand::Search => self.run_authority_search(cx).await,
            CliCommand::Index if self.cli_input.complete_quality => {
                self.run_authority_quality_completion(cx).await
            }
            CliCommand::Index if self.cli_input.complete_fast => {
                self.run_authority_fast_completion(cx).await
            }
            CliCommand::Index if self.cli_input.migrate_model => {
                Box::pin(self.run_authority_model_migration(cx)).await
            }
            CliCommand::AppendBatch => self.run_authority_append(cx).await,
            CliCommand::Delete => self.run_authority_delete(cx).await,
            CliCommand::Recover => self.run_authority_recover(cx),
            CliCommand::Repair => self.run_authority_repair(cx).await,
            CliCommand::Rollback => self.run_authority_rollback(cx),
            CliCommand::Export => {
                self.run_authority_export_with_writer(cx, &mut io::stdout())
                    .await
            }
            CliCommand::Fetch => {
                self.run_authority_fetch_with_writer(cx, &mut io::stdout())
                    .await
            }
            CliCommand::Status | CliCommand::Doctor => {
                self.run_authority_diagnostics_with_writer(cx, &mut io::stdout())
                    .await
            }
            _ => Err(refused("unsupported authority command")),
        }
    }

    #[allow(clippy::future_not_send)]
    pub(super) async fn run_authority_fetch_with_writer<W: Write>(
        &self,
        cx: &Cx,
        writer: &mut W,
    ) -> SearchResult<()> {
        self.cli_input.validate_authority_selection()?;
        retained_search_checkpoint(cx)?;
        let path = self
            .cli_input
            .authority_receipt
            .clone()
            .ok_or_else(|| refused("fetch requires --authority-receipt PATH"))?;
        let window = self
            .cli_input
            .authority_fetch
            .clone()
            .ok_or_else(|| refused("fetch requires --doc-id ID"))?;
        NativeSourceWindow::validate_many(std::slice::from_ref(&window))?;
        let current = self.cli_input.authority_current_receipt.clone();
        let max_image_bytes = self
            .cli_input
            .authority_max_image_bytes
            .unwrap_or(DEFAULT_IMAGE_BYTES);
        let max_source_bytes = self
            .cli_input
            .authority_max_source_bytes
            .unwrap_or(DEFAULT_SOURCE_BYTES);
        let format = if self.cli_input.format == OutputFormat::Jsonl {
            OutputFormat::Jsonl
        } else {
            OutputFormat::Json
        };
        let context = cx.clone();
        let fetch = move || {
            let receipt = NativeGenerationReceipt::read(&path)?;
            let (document, selected_history_of_sha256) = if current.is_some() {
                let (_root, snapshot) =
                    receipt.open_read_selection(&context, current.as_deref(), max_image_bytes)?;
                let document =
                    snapshot.source_document(&context, window.doc_id(), max_source_bytes)?;
                let history = snapshot
                    .retained_snapshot()
                    .selected_history_of()
                    .map(|head| sha256_digest_hex(head.fingerprint()));
                (document, history)
            } else {
                let document = receipt.current_source_document(
                    &context,
                    window.doc_id(),
                    max_image_bytes,
                    max_source_bytes,
                )?;
                (document, None)
            };
            let envelope = OutputEnvelope::success(
                AuthorityFetch {
                    schema: "fsfs.native-authority-fetch.v1",
                    source: "retained_snapshot",
                    generation: receipt.generation,
                    authority_sha256: sha256_digest_hex(receipt.authority()?.fingerprint()),
                    selected_history_of_sha256,
                    document: window.resolve(document.as_ref())?,
                },
                meta_for_format("fetch", format),
                iso_timestamp_now(),
            );
            NativeSourceWindow::encode_reply(&envelope, format == OutputFormat::Json)
        };
        let bytes = if cx.blocking_pool_handle().is_some() {
            Self::search_blocking(cx, fetch).await??
        } else {
            fetch()?
        };
        retained_search_checkpoint(cx)?;
        writer.write_all(&bytes)?;
        writer.flush()?;
        Ok(())
    }

    #[allow(clippy::future_not_send)]
    pub(super) async fn run_authority_export_with_writer<W: Write>(
        &self,
        cx: &Cx,
        writer: &mut W,
    ) -> SearchResult<()> {
        self.cli_input.validate_authority_selection()?;
        retained_search_checkpoint(cx)?;
        let path =
            self.cli_input.authority_receipt.clone().ok_or_else(|| {
                inventory_export_error("export requires --authority-receipt PATH")
            })?;
        let current = self.cli_input.authority_current_receipt.clone();
        let max_image_bytes = self
            .cli_input
            .authority_max_image_bytes
            .unwrap_or(DEFAULT_IMAGE_BYTES);
        let max_source_bytes = self
            .cli_input
            .authority_max_source_bytes
            .unwrap_or(DEFAULT_SOURCE_BYTES)
            .min(NATIVE_INVENTORY_MAX_BYTES);
        let after = self.cli_input.authority_export_after_id.clone();
        let page_limit = self.cli_input.overrides.limit.or_else(|| {
            after
                .as_ref()
                .map(|_| crate::adapters::cli::MAX_EXPORT_PAGE_DOCUMENTS)
        });
        let context = cx.clone();
        let export = move || {
            let receipt = NativeGenerationReceipt::read(&path)?;
            if page_limit.is_none() && receipt.documents > NATIVE_INVENTORY_MAX_DOCUMENTS {
                return Err(inventory_export_error(
                    "source exceeds the inventory document limit",
                ));
            }
            let documents = if current.is_some() {
                let (_root, snapshot) =
                    receipt.open_read_selection(&context, current.as_deref(), max_image_bytes)?;
                if let Some(limit) = page_limit {
                    snapshot.source_document_page(
                        &context,
                        after.as_deref(),
                        limit,
                        max_source_bytes,
                    )?
                } else {
                    snapshot.source_documents(&context, max_source_bytes)?
                }
            } else if let Some(limit) = page_limit {
                receipt.export_current_source_page(
                    &context,
                    after.as_deref(),
                    limit,
                    max_image_bytes,
                    max_source_bytes,
                )?
            } else {
                receipt.export_current_source_documents(
                    &context,
                    max_image_bytes,
                    max_source_bytes,
                )?
            };
            encode_native_inventory(&context, &documents, max_source_bytes)
        };
        let inventory = if cx.blocking_pool_handle().is_some() {
            Self::search_blocking(cx, export).await??
        } else {
            export()?
        };
        retained_search_checkpoint(cx)?;
        writer.write_all(&inventory)?;
        writer.flush()?;
        Ok(())
    }

    #[allow(clippy::future_not_send)]
    pub(super) async fn run_authority_diagnostics_with_writer<W: Write>(
        &self,
        cx: &Cx,
        writer: &mut W,
    ) -> SearchResult<()> {
        self.run_authority_diagnostics_with_loader(cx, writer, |tier| {
            self.load_authority_model(cx, tier)
        })
        .await
    }

    #[allow(clippy::future_not_send)]
    pub(super) async fn run_authority_diagnostics_with_loader<W, F, Fut>(
        &self,
        cx: &Cx,
        writer: &mut W,
        load: F,
    ) -> SearchResult<()>
    where
        W: Write,
        F: FnMut(EmbedderTierTag) -> Fut,
        Fut: Future<Output = SearchResult<Arc<dyn Embedder>>>,
    {
        retained_search_checkpoint(cx)?;
        self.cli_input.validate_authority_selection()?;
        let command = self.cli_input.command;
        if !matches!(command, CliCommand::Status | CliCommand::Doctor) {
            return Err(refused("diagnostics require status or doctor"));
        }
        let path = self
            .cli_input
            .authority_receipt
            .clone()
            .ok_or_else(|| refused("diagnostics require --authority-receipt PATH"))?;
        let current = self.cli_input.authority_current_receipt.clone();
        let max_image_bytes = self
            .cli_input
            .authority_max_image_bytes
            .unwrap_or(DEFAULT_IMAGE_BYTES);
        let max_source_bytes = self
            .cli_input
            .authority_max_source_bytes
            .unwrap_or(DEFAULT_SOURCE_BYTES);
        let context = cx.clone();
        let started = Instant::now();
        let check_models = self.cli_input.authority_check_models;
        let inspect = move || {
            retained_search_checkpoint(&context)?;
            let receipt = NativeGenerationReceipt::read(&path)?;
            let (root, snapshot) =
                receipt.open_read_selection(&context, current.as_deref(), max_image_bytes)?;
            let source_documents_verified = if check_models {
                Some(check_retained_build_source(
                    &context,
                    &receipt,
                    &snapshot,
                    max_source_bytes,
                )?)
            } else if command == CliCommand::Doctor {
                let documents = snapshot.source_documents(&context, max_source_bytes)?;
                Some(
                    u64::try_from(documents.len())
                        .map_err(|_| refused("source count overflowed"))?,
                )
            } else {
                None
            };
            retained_search_checkpoint(&context)?;
            let report = AuthorityDiagnostics::from_snapshot(
                &receipt,
                &snapshot,
                command,
                max_image_bytes,
                max_source_bytes,
                source_documents_verified,
            )?;
            Ok::<_, SearchError>((report, check_models.then_some((receipt, root))))
        };
        let (mut payload, selection) = if cx.blocking_pool_handle().is_some() {
            Self::search_blocking(cx, inspect).await??
        } else {
            inspect()?
        };
        if let Some((receipt, root)) = selection {
            let check = self.check_authority_models(cx, &receipt, load).await?;
            // Model admission can take seconds. A concurrent publish must not
            // produce instructions for migrating a now-historical selection.
            let context = cx.clone();
            let confirm = move || {
                receipt
                    .open_on_root(&context, &root, max_image_bytes)
                    .map(drop)
            };
            if cx.blocking_pool_handle().is_some() {
                Self::search_blocking(cx, confirm).await??;
            } else {
                confirm()?;
            }
            payload.model_execution = "loader_only";
            payload.model_check = Some(check);
        }
        retained_search_checkpoint(cx)?;
        with_buffered_output(writer, |writer| {
            if self.cli_input.format == OutputFormat::Table {
                return payload.write_table(writer);
            }
            let meta = meta_for_format(payload.operation, self.cli_input.format)
                .with_duration_ms(u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX));
            let envelope = OutputEnvelope::success(payload, meta, iso_timestamp_now());
            emit_envelope(&envelope, self.cli_input.format, writer)
        })
    }
}
