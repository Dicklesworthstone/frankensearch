//! Restore an authenticated native ancestor under a new authority sequence.
//!
//! The restored artifact generation and immutable component bytes retain their
//! original identities. Only a new activation and its durable recovery receipt
//! are published; already-open readers keep their own retained generations.

use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use asupersync::Cx;
use frankensearch::native_ann::{
    NativeGenerationReceipt, NativeGenerationRollback, rollback_native_generation,
};
use frankensearch_core::{SearchError, SearchResult};

use super::authority_recovery::authority_delivery_failure;
use super::authority_search::DEFAULT_IMAGE_BYTES;
use super::{FsfsRuntime, iso_timestamp_now, retained_search_checkpoint, sha256_digest_hex};
use crate::OutputFormat;
use crate::adapters::format_emitter::{
    emit_envelope, meta_for_format, terminal_safe, with_buffered_output,
};
use crate::output_schema::OutputEnvelope;

fn required_path<'a>(path: Option<&'a Path>, field: &str) -> SearchResult<&'a Path> {
    path.filter(|path| !path.as_os_str().is_empty())
        .ok_or_else(|| SearchError::InvalidConfig {
            field: format!("rollback.authority_{field}"),
            value: String::new(),
            reason: format!(
                "native rollback requires --authority-{} PATH",
                field.replace('_', "-")
            ),
        })
}

fn output_locator(path: &Path) -> SearchResult<PathBuf> {
    let leaf = path.file_name().ok_or_else(|| SearchError::InvalidConfig {
        field: "rollback.authority_output_receipt".to_owned(),
        value: String::new(),
        reason: "the output receipt must name a new file".to_owned(),
    })?;
    let parent = fs::canonicalize(
        path.parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new(".")),
    )?;
    Ok(parent.join(leaf))
}

impl FsfsRuntime {
    pub(super) fn run_authority_rollback(&self, cx: &Cx) -> SearchResult<()> {
        self.run_authority_rollback_with_writer(cx, &mut io::stdout())
    }

    pub(super) fn run_authority_rollback_with_writer<W: Write>(
        &self,
        cx: &Cx,
        writer: &mut W,
    ) -> SearchResult<()> {
        self.cli_input.validate_authority_selection()?;
        retained_search_checkpoint(cx)?;
        if self.config.pressure.degradation_override
            == crate::config::DegradationOverrideMode::ForcePaused
        {
            return Err(super::degradation_refusal(
                self.config.pressure.degradation_override,
                "restoring an index generation",
            ));
        }
        let current_path = required_path(self.cli_input.authority_receipt.as_deref(), "receipt")?;
        let target_path = required_path(
            self.cli_input.authority_target_receipt.as_deref(),
            "target_receipt",
        )?;
        let output_path = output_locator(required_path(
            self.cli_input.authority_output_receipt.as_deref(),
            "output_receipt",
        )?)?;
        let started = Instant::now();
        let current = NativeGenerationReceipt::read(current_path)?;
        let target = NativeGenerationReceipt::read(target_path)?;
        let max_image_bytes = self
            .cli_input
            .authority_max_image_bytes
            .unwrap_or(DEFAULT_IMAGE_BYTES);
        // A synchronous publication boundary cannot lose committed knowledge to
        // a cancelled join after the durable authority write has completed.
        let published = rollback_native_generation(
            cx,
            &NativeGenerationRollback {
                current: &current,
                target: &target,
                receipt_path: &output_path,
                max_image_bytes,
                allow_damaged_current: self.cli_input.authority_allow_damaged_current,
                reconcile_unknown: true,
            },
        )
        .map_err(|error| SearchError::SubsystemError {
            subsystem: "fsfs_authority_rollback",
            source: Box::new(error),
        })?;
        let authority = published.snapshot.authority();
        let report = serde_json::json!({
            "backend": "native_authority",
            "operation": "rollback",
            "publication": "committed",
            "serving": "activated",
            "receipt": output_path,
            "authority_changed": true,
            "authority": published.receipt.authority,
            "authority_sequence": authority.sequence,
            "authority_sha256": sha256_digest_hex(authority.fingerprint()),
            "generation": published.receipt.generation,
            "replaces": current.authority,
            "restores": target.authority,
            "topology_before": current.topology_name(),
            "topology": published.receipt.topology_name(),
            "documents": published.receipt.documents,
            "source_checkpoint": published.snapshot.metadata().commit_range,
            "current_admission": if self.cli_input.authority_allow_damaged_current {
                "control_manifest_only"
            } else {
                "complete_generation"
            },
            "model_inference": false,
        });
        let outcome = report.clone();
        let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        with_buffered_output(writer, |writer| {
            if self.cli_input.format == OutputFormat::Table {
                writeln!(writer, "Native authority rollback committed")?;
                writeln!(
                    writer,
                    "Restored generation {} ({} documents, {}); authority sequence {}",
                    published.receipt.generation.sequence,
                    published.receipt.documents,
                    published.receipt.topology_name(),
                    authority.sequence,
                )?;
                writeln!(
                    writer,
                    "Selection receipt: {}",
                    terminal_safe(&output_path.to_string_lossy())
                )?;
                return Ok(());
            }
            emit_envelope(
                &OutputEnvelope::success(
                    report,
                    meta_for_format("rollback", self.cli_input.format).with_duration_ms(elapsed_ms),
                    iso_timestamp_now(),
                ),
                self.cli_input.format,
                writer,
            )
        })
        .map_err(|source| {
            authority_delivery_failure(
                source,
                outcome,
                &output_path,
                "Native authority rollback committed, but its result could not be delivered.",
            )
        })
    }
}
