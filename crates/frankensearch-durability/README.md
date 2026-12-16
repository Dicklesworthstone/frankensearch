# frankensearch-durability

RaptorQ durability primitives for frankensearch indices.

## Overview

`FileProtector` writes a separate RaptorQ repair trailer alongside each source
file. Protecting `segment.bin` leaves its bytes unchanged and creates
`segment.bin.fec`. Verification checks the length and digest against the
sidecar. Recovery needs a valid sidecar from the intended file version and
enough usable symbols. Keep independent backups.

Keep the source stable during protection and verification. Use
`FileProtector::can_protect_len` to check the single-block size limit before
encoding a large file. For FSVI indexes, `FsviProtector` coordinates access
with the index reader and writer.

## Key Types

### Codec

- `RepairCodec` / `RepairCodecConfig` - configurable RaptorQ encode/decode facade
- `DefaultSymbolCodec` / `CodecFacade` - default symbol codec implementation
- `EncodedPayload` / `DecodedPayload` - encoded/decoded data wrappers
- `VerifyResult` - intact or corrupted, with a repairability flag for corruption
- `classify_decode_failure` - categorizes decode failures for diagnostics

### File Protection

- `FileProtector` - protects, verifies, and repairs files using sidecars
- `DurabilityProvider` - trait for pluggable durability backends
- `NoopDurability` - no-op implementation for when durability is disabled
- `FileHealth` / `FileVerifyResult` - file integrity status
- `FileRepairOutcome` / `FileProtectionResult` - repair and protection results
- `DirectoryHealthReport` / `DirectoryProtectionReport` - directory-wide health summaries
- `RepairPipelineConfig` - configuration for multi-file repair orchestration

### FSVI Protection

- `FsviProtector` - specialized protector for FSVI vector index files
- `FsviVerifyResult` / `FsviRepairResult` / `FsviProtectionResult` - FSVI-specific outcomes

### Repair Trailer Format

- `RepairTrailerHeader` - binary trailer header with magic bytes and version
- `RepairSymbol` - individual repair symbol stored in the trailer
- `serialize_repair_trailer` / `deserialize_repair_trailer` - trailer I/O

### Metrics

- `DurabilityMetrics` / `DurabilityMetricsSnapshot` - protection/repair telemetry counters
- `DurabilityConfig` - global durability configuration

## Usage

This executable example protects a temporary file, detects a one-bit error
in a copy and recovers the original bytes in memory. In an edition 2024
Cargo binary, use these dependencies in `Cargo.toml` and the Rust code in
`src/main.rs`. No optional features are required.

```toml
[dependencies]
frankensearch-durability = "=0.5.0"
tempfile = "=3.27.0"
```

```rust
use std::{fs, sync::Arc};
use frankensearch_durability::{
    DefaultSymbolCodec, DurabilityConfig, FileProtector, FileRecoveryOutcome,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let source = dir.path().join("segment.bin");
    let damaged = dir.path().join("damaged.bin");
    let original = vec![42_u8; 700];
    fs::write(&source, &original)?;

    let config = DurabilityConfig {
        symbol_size: 256,
        repair_overhead: 2.0,
        ..DurabilityConfig::default()
    };
    let protector = FileProtector::new(Arc::new(DefaultSymbolCodec), config)?;
    let sidecar = protector.protect_file(&source)?.sidecar_path;
    assert!(protector.verify_file(&source, &sidecar)?.healthy);

    let mut copy = original.clone();
    copy[17] ^= 1;
    fs::write(&damaged, &copy)?;
    assert!(!protector.verify_file(&damaged, &sidecar)?.healthy);
    let recovery = protector.recover_file_bytes(&damaged, &sidecar)?;
    assert!(matches!(recovery, FileRecoveryOutcome::Recovered { bytes, .. } if bytes == original));
    assert_eq!(fs::read(&damaged)?, copy);
    Ok(())
}
```

Run `cargo run` to check both files. Use `repair_file` when you want to
replace a damaged file after recovery. Check `FileRepairOutcome` for
`Unrecoverable` even when the call returns `Ok`.

## Dependency Graph Position

```text
frankensearch-core
  ^
  |
frankensearch-durability
  ^
  |-- frankensearch-fsfs
  |-- frankensearch-quill (optional, feature: durability)
  |-- frankensearch (root, optional, feature: durability)
```

## License

MIT License with the OpenAI/Anthropic Rider. See [LICENSE](../../LICENSE).
