//! Wire-level recovery fences for mutable v1 and immutable v2 FSVI files.

use std::path::Path;

use crate::generation::ARTIFACT_GENERATION_IDENTITY_SCHEMA_V1;
use crate::{SearchError, SearchResult};

const V1_RECORD_BYTES: usize = 16;
const V2_FIXED_BYTES: usize = 332;
const V2_MAX_IDENTITY_BYTES: usize = 1024 * 1024;

/// Protect surviving index-generation evidence before installing reconstructed bytes.
///
/// A truncated or checksum-damaged known header can itself be repaired. A
/// recognized header with an intact checksum must survive byte-for-byte, as
/// must an acknowledged tombstone on the same legacy record. The caller holds
/// the publication/repair lock and verifies the reconstructed image separately.
///
/// # Errors
///
/// Returns a version mismatch for a future FSVI and a generation conflict if
/// the candidate would overwrite an intact header or clear a matching tombstone.
pub fn validate_fsvi_repair_candidate(
    path: &Path,
    current: &[u8],
    recovered: &[u8],
) -> SearchResult<()> {
    let Some(prefix) = current.first_chunk::<6>() else {
        return Ok(());
    };
    if &prefix[..4] != b"FSVI" {
        return Ok(());
    }
    let (header, records) = match u16::from_le_bytes([prefix[4], prefix[5]]) {
        1 => match legacy_header(current) {
            Some((header, records)) => (header, records),
            None => return Ok(()),
        },
        2 => match identity_header(current) {
            Some(header) => (header, 0),
            None => return Ok(()),
        },
        found if found > 2 => {
            return Err(SearchError::IndexVersionMismatch { expected: 2, found });
        }
        _ => return Ok(()),
    };
    let conflict = |reason: &str| SearchError::InvalidConfig {
        field: "fsvi.repair_generation".to_owned(),
        value: path.display().to_string(),
        reason: reason.to_owned(),
    };
    let Some(recovered_body) = recovered.strip_prefix(header) else {
        return Err(conflict(
            "repair image would replace a different checksum-valid FSVI header",
        ));
    };
    let current_rows = current[header.len()..]
        .as_chunks::<V1_RECORD_BYTES>()
        .0
        .iter()
        .take(records);
    let recovered_rows = recovered_body.as_chunks::<V1_RECORD_BYTES>().0;
    for (row, repair) in current_rows.zip(recovered_rows) {
        // The first 14 bytes identify the same legacy record. Bit zero of
        // the trailing little-endian flags is the in-place tombstone.
        if row[..14] == repair[..14] && row[14] & 1 != 0 && repair[14] & 1 == 0 {
            return Err(conflict(
                "repair image would resurrect a tombstoned legacy row",
            ));
        }
    }
    Ok(())
}

fn skip_legacy_string(bytes: &[u8]) -> Option<&[u8]> {
    let (length, rest) = bytes.split_first_chunk::<2>()?;
    let (string, rest) = rest.split_at_checked(usize::from(u16::from_le_bytes(*length)))?;
    std::str::from_utf8(string).ok()?;
    Some(rest)
}

fn checksum_valid(header: &[u8]) -> bool {
    let Some(offset) = header.len().checked_sub(4) else {
        return false;
    };
    let (content, checksum) = header.split_at(offset);
    crc32fast::hash(content).to_le_bytes().as_slice() == checksum
}

fn legacy_header(bytes: &[u8]) -> Option<(&[u8], usize)> {
    let tail = skip_legacy_string(skip_legacy_string(bytes.get(6..)?)?)?;
    // dimension, quantization, generation/nonce, record count, vector offset, CRC
    let fields = tail.first_chunk::<28>()?;
    if fields[..4] == [0; 4] || fields[4] > 1 {
        return None;
    }
    let records = usize::try_from(u64::from_le_bytes(fields[8..16].try_into().ok()?)).ok()?;
    let end = bytes.len() - tail.len() + fields.len();
    let header = &bytes[..end];
    checksum_valid(header).then_some((header, records))
}

fn identity_header(bytes: &[u8]) -> Option<&[u8]> {
    let size = usize::try_from(u32::from_le_bytes(*bytes.get(6..)?.first_chunk::<4>()?)).ok()?;
    let minimum = V2_FIXED_BYTES + 4;
    if !(minimum..=minimum + 3 * V2_MAX_IDENTITY_BYTES).contains(&size) {
        return None;
    }
    let header = bytes.get(..size)?;
    // Binding schema, quantization and flags; bytes 14..16 carry the publication nonce.
    if header[10..12] != 1_u16.to_le_bytes() || header[12] > 1 || header[13] != 0 {
        return None;
    }
    if header[16..20] == [0; 4]
        || usize::try_from(u64::from_le_bytes(header[20..28].try_into().ok()?)).is_err()
        || header[36..38] != ARTIFACT_GENERATION_IDENTITY_SCHEMA_V1.to_le_bytes()
        || header[38..40] != [0; 2]
        || header[48..64] == [0; 16]
    {
        return None;
    }
    // Three canonical identity payloads follow the eight fixed SHA-256 fields.
    let mut expected_size = minimum;
    for length in header[64..76].as_chunks::<4>().0 {
        let length = usize::try_from(u32::from_le_bytes(*length)).ok()?;
        if !(1..=V2_MAX_IDENTITY_BYTES).contains(&length) {
            return None;
        }
        expected_size += length;
    }
    if expected_size != size
        || header[76..V2_FIXED_BYTES]
            .as_chunks::<32>()
            .0
            .contains(&[0; 32])
        || !checksum_valid(header)
    {
        return None;
    }
    Some(header)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn checksum(bytes: &mut [u8]) {
        let offset = bytes.len() - 4;
        let crc = crc32fast::hash(&bytes[..offset]);
        bytes[offset..].copy_from_slice(&crc.to_le_bytes());
    }

    fn legacy() -> Vec<u8> {
        let mut header = b"FSVI\x01\x00\x02\x00id\x01\x00r".to_vec();
        header.extend_from_slice(&32_u32.to_le_bytes());
        header.extend_from_slice(&[1, 4, 2, 0]);
        header.extend_from_slice(&1_u64.to_le_bytes());
        header.extend_from_slice(&64_u64.to_le_bytes());
        header.extend_from_slice(&[0; 4]);
        checksum(&mut header);
        header
    }

    #[test]
    fn damaged_legacy_header_is_repairable_but_a_valid_conflicting_header_is_protected() {
        let path = Path::new("vectors.fsvi");
        let header = legacy();
        for end in 0..header.len() {
            assert!(validate_fsvi_repair_candidate(path, &header[..end], b"").is_ok());
        }
        assert!(validate_fsvi_repair_candidate(path, &header, b"").is_err());
        let mut changed = header.clone();
        changed[8] ^= 1;
        assert!(validate_fsvi_repair_candidate(path, &changed, &header).is_ok());
        checksum(&mut changed);
        assert!(validate_fsvi_repair_candidate(path, &changed, &header).is_err());
        changed[8] = 0xff;
        checksum(&mut changed);
        assert!(validate_fsvi_repair_candidate(path, &changed, &header).is_ok());
    }

    #[test]
    fn tombstone_fence_is_limited_to_matching_records_in_the_directory() {
        let path = Path::new("vectors.fsvi");
        let mut current = legacy();
        let start = current.len();
        current.extend_from_slice(&[0; V1_RECORD_BYTES * 2]);
        let pristine = current.clone();
        current[start + V1_RECORD_BYTES + 14] = 1;
        assert!(validate_fsvi_repair_candidate(path, &current, &pristine).is_ok());
        current[start + 14] = 1;
        assert!(validate_fsvi_repair_candidate(path, &current, &pristine).is_err());
        assert!(validate_fsvi_repair_candidate(path, &current, &current).is_ok());
        current[start] = 99;
        assert!(validate_fsvi_repair_candidate(path, &current, &pristine).is_ok());
    }

    #[test]
    fn v2_requires_a_bounded_checksummed_envelope_and_refuses_future_versions() {
        let path = Path::new("vectors.fsvi");
        let size = V2_FIXED_BYTES + 3 + 4;
        let mut header = vec![0; size];
        header[..6].copy_from_slice(b"FSVI\x02\x00");
        header[6..10].copy_from_slice(&u32::try_from(size).unwrap().to_le_bytes());
        header[10] = 1;
        header[16] = 32;
        header[36] = 1;
        header[48] = 1;
        for offset in [64, 68, 72] {
            header[offset] = 1;
        }
        header[76..V2_FIXED_BYTES].fill(1);
        checksum(&mut header);
        assert!(validate_fsvi_repair_candidate(path, &header, &header).is_ok());
        assert!(validate_fsvi_repair_candidate(path, &header, b"").is_err());
        for end in 0..header.len() {
            assert!(validate_fsvi_repair_candidate(path, &header[..end], b"").is_ok());
        }
        for offset in [6, 10, 12, 13, 36, 38, 64] {
            let mut invalid = header.clone();
            invalid[offset] = 255;
            checksum(&mut invalid);
            assert!(validate_fsvi_repair_candidate(path, &invalid, b"").is_ok());
        }
        assert!(matches!(
            validate_fsvi_repair_candidate(path, b"FSVI\x03\x00", b""),
            Err(SearchError::IndexVersionMismatch {
                expected: 2,
                found: 3
            })
        ));
    }
}
