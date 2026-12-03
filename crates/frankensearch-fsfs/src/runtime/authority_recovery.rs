//! Reconcile a native publication receipt without rebuilding or republishing.
//!
//! The synchronous reconciliation boundary preserves commit knowledge even if
//! reader admission or result delivery subsequently fails. Recovery never
//! adopts a successor in place of the exact receipted attempt.

use std::io::{self, Write};
use std::path::Path;
use std::time::Instant;

use asupersync::Cx;
use frankensearch::native_ann::{NativeGenerationReceipt, recover_native_generation};
use frankensearch_core::{SearchError, SearchResult};

use super::authority_search::DEFAULT_IMAGE_BYTES;
use super::{FsfsRuntime, iso_timestamp_now, retained_search_checkpoint};
use crate::OutputFormat;
use crate::adapters::format_emitter::{
    emit_envelope, meta_for_format, terminal_safe, with_buffered_output,
};
use crate::output_schema::{
    OutputEnvelope, OutputError, OutputErrorCode, exit_code_for, output_error_from,
};

/// Preserve a native operation's publication knowledge and its explicit local
/// receipt locator through ordinary public error rendering. This does not mark
/// an error as already emitted: the process still owns its error output.
#[derive(Debug)]
pub(crate) struct AuthorityOperationError {
    output: OutputError,
    source: SearchError,
}

impl AuthorityOperationError {
    pub(crate) fn output_error(&self) -> OutputError {
        self.output.clone()
    }
}

impl std::fmt::Display for AuthorityOperationError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("native authority operation requires its retained outcome")
    }
}

impl std::error::Error for AuthorityOperationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.source)
    }
}

fn with_receipt(mut report: serde_json::Value, receipt: &Path) -> serde_json::Value {
    report["receipt"] = serde_json::json!(receipt);
    report
}

fn preserve_outcome(source: SearchError, output: OutputError) -> SearchError {
    SearchError::SubsystemError {
        subsystem: "fsfs_authority_operation",
        source: Box::new(AuthorityOperationError { output, source }),
    }
}

/// Attach the caller's actual input receipt path to a typed library outcome.
/// This is a recovery locator, not a claim that the referenced attempt won.
pub(super) fn recovery_failure(source: SearchError, receipt: &Path) -> SearchError {
    let mut output = output_error_from(&source);
    if let Some(report) = output.authority_publication.take() {
        output.authority_publication = Some(with_receipt(report, receipt));
    }
    output.suggestion = Some(format!(
        "Reconcile this exact saved attempt with fsfs recover --authority-receipt PATH before retrying a mutation. Receipt: {}",
        terminal_safe(&receipt.to_string_lossy()),
    ));
    preserve_outcome(source, output)
}

pub(super) fn authority_delivery_failure(
    source: SearchError,
    report: serde_json::Value,
    receipt: &Path,
    message: &'static str,
) -> SearchError {
    let mut report = with_receipt(report, receipt);
    report["reason"] = serde_json::json!("result_delivery_failed");
    let mut output = OutputError::new(
        OutputErrorCode::SUBSYSTEM_ERROR,
        message,
        exit_code_for(&source),
    )
    .with_suggestion(format!(
        "Use fsfs recover --authority-receipt PATH to inspect the same saved attempt. Receipt: {}",
        terminal_safe(&receipt.to_string_lossy()),
    ));
    output.authority_publication = Some(report);
    preserve_outcome(source, output)
}

impl FsfsRuntime {
    pub(super) fn run_authority_recover(&self, cx: &Cx) -> SearchResult<()> {
        self.run_authority_recover_with_writer(cx, &mut io::stdout())
    }

    pub(super) fn run_authority_recover_with_writer<W: Write>(
        &self,
        cx: &Cx,
        writer: &mut W,
    ) -> SearchResult<()> {
        self.cli_input.validate_authority_selection()?;
        retained_search_checkpoint(cx)?;
        // Reconciliation can durably complete or clear the original LOCK
        // attempt frame, so the explicit pause policy still governs this write.
        if self.config.pressure.degradation_override
            == crate::config::DegradationOverrideMode::ForcePaused
        {
            return Err(super::degradation_refusal(
                self.config.pressure.degradation_override,
                "reconciling an index publication",
            ));
        }
        let receipt_path = self.cli_input.authority_receipt.as_deref().ok_or_else(|| {
            SearchError::InvalidConfig {
                field: "recover.authority_receipt".to_owned(),
                value: String::new(),
                reason: "native recovery requires --authority-receipt PATH".to_owned(),
            }
        })?;
        let started = Instant::now();
        let receipt = NativeGenerationReceipt::read(receipt_path)?;
        // Do not put this operation behind a cancellable join: reconciliation
        // may complete the original publication before the caller is resumed.
        let recovered = recover_native_generation(
            cx,
            &receipt,
            self.cli_input
                .authority_max_image_bytes
                .unwrap_or(DEFAULT_IMAGE_BYTES),
        )
        .map_err(|error| {
            recovery_failure(
                SearchError::SubsystemError {
                    subsystem: "fsfs_authority_recovery",
                    source: Box::new(error),
                },
                receipt_path,
            )
        })?;
        let mut report = with_receipt(recovered.report(), receipt_path);
        report["backend"] = serde_json::json!("native_authority");
        report["operation"] = serde_json::json!("recover");
        report["generation"] = serde_json::json!(receipt.generation);
        report["generation_changed"] = serde_json::json!(false);
        report["model_inference"] = serde_json::json!(false);
        // Preserve the protocol result before serialization consumes the
        // success payload. No checkpoint follows a known reconciliation.
        let outcome = report.clone();
        let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        with_buffered_output(writer, |writer| {
            if self.cli_input.format == OutputFormat::Table {
                writeln!(writer, "Native authority recovery")?;
                writeln!(
                    writer,
                    "Publication: {}; reconciliation: {}; serving: {}",
                    report["publication"].as_str().unwrap_or("unknown"),
                    report["reconciliation"].as_str().unwrap_or("unknown"),
                    report["serving"].as_str().unwrap_or("not_activated"),
                )?;
                writeln!(
                    writer,
                    "Receipt: {}",
                    terminal_safe(&receipt_path.to_string_lossy()),
                )?;
                if recovered.snapshot.is_some() {
                    writeln!(writer, "The exact receipted generation was admitted.")?;
                } else {
                    writeln!(
                        writer,
                        "No reader was activated; this recovery did not publish a new generation."
                    )?;
                }
                return Ok(());
            }
            emit_envelope(
                &OutputEnvelope::success(
                    report,
                    meta_for_format("recover", self.cli_input.format).with_duration_ms(elapsed_ms),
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
                receipt_path,
                "Native authority recovery finished, but its result could not be delivered.",
            )
        })
    }
}
