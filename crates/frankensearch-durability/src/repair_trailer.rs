use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::PathBuf;

use frankensearch_core::{SearchError, SearchResult};

/// Magic prefix for durability sidecar trailers.
pub const REPAIR_TRAILER_MAGIC: [u8; 4] = *b"FSDR";
/// Binary trailer version.
pub const REPAIR_TRAILER_VERSION: u16 = 2;

const FIXED_HEADER_BYTES: usize = 4 + 2 + 4 + 4 + 8 + 4 + 8 + 4;
const TRAILER_CRC_BYTES: usize = 4;
pub(crate) const MIN_TRAILER_BYTES: usize = FIXED_HEADER_BYTES + TRAILER_CRC_BYTES;
const LENGTH_PREFIX_BYTES: usize = 8;
const STREAM_BUFFER_BYTES: usize = 64 * 1024;

/// Header metadata stored before serialized repair symbols.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RepairTrailerHeader {
    pub symbol_size: u32,
    pub k_source: u32,
    pub source_len: u64,
    pub source_crc32: u32,
    pub source_xxh3: u64,
    pub repair_symbol_count: u32,
}

/// One repair symbol entry in the trailer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepairSymbol {
    pub esi: u32,
    pub data: Vec<u8>,
}

/// Serialize trailer header + repair symbols + trailer CRC32.
pub fn serialize_repair_trailer(
    header: &RepairTrailerHeader,
    symbols: &[RepairSymbol],
) -> SearchResult<Vec<u8>> {
    let mut bytes = Vec::new();
    write_repair_trailer(&mut bytes, header, symbols)?;
    Ok(bytes)
}

/// Write the existing trailer format without allocating a second copy of the
/// repair payload. The caller owns buffering, flushing, and atomic publication.
pub(crate) fn write_repair_trailer(
    writer: &mut impl Write,
    header: &RepairTrailerHeader,
    symbols: &[RepairSymbol],
) -> SearchResult<()> {
    let expected =
        usize::try_from(header.repair_symbol_count).map_err(|_| SearchError::InvalidConfig {
            field: "repair_symbol_count".to_owned(),
            value: header.repair_symbol_count.to_string(),
            reason: "cannot convert to usize".to_owned(),
        })?;
    if symbols.len() != expected {
        return Err(SearchError::InvalidConfig {
            field: "repair_symbol_count".to_owned(),
            value: header.repair_symbol_count.to_string(),
            reason: format!("does not match symbol payload count {}", symbols.len()),
        });
    }

    let mut checksum = crc32fast::Hasher::new();
    let mut write_part = |bytes: &[u8]| -> std::io::Result<()> {
        writer.write_all(bytes)?;
        checksum.update(bytes);
        Ok(())
    };
    write_part(&REPAIR_TRAILER_MAGIC)?;
    write_part(&REPAIR_TRAILER_VERSION.to_le_bytes())?;
    write_part(&header.symbol_size.to_le_bytes())?;
    write_part(&header.k_source.to_le_bytes())?;
    write_part(&header.source_len.to_le_bytes())?;
    write_part(&header.source_crc32.to_le_bytes())?;
    write_part(&header.source_xxh3.to_le_bytes())?;
    write_part(&header.repair_symbol_count.to_le_bytes())?;

    for symbol in symbols {
        write_part(&symbol.esi.to_le_bytes())?;
        let symbol_len =
            u32::try_from(symbol.data.len()).map_err(|_| SearchError::InvalidConfig {
                field: "repair_symbol".to_owned(),
                value: symbol.data.len().to_string(),
                reason: "symbol byte length exceeds u32".to_owned(),
            })?;
        write_part(&symbol_len.to_le_bytes())?;
        write_part(&symbol.data)?;
    }

    writer.write_all(&checksum.finalize().to_le_bytes())?;
    Ok(())
}

/// Deserialize and validate a repair trailer.
pub fn deserialize_repair_trailer(
    bytes: &[u8],
) -> SearchResult<(RepairTrailerHeader, Vec<RepairSymbol>)> {
    let mut symbols = Vec::new();
    let header = visit_repair_trailer(bytes, |esi, data| {
        symbols.push(RepairSymbol {
            esi,
            data: data.to_vec(),
        });
    })?;
    Ok((header, symbols))
}

/// Validate the complete trailer and return its header without copying symbol payloads.
///
/// Witness checks need only the header, but must still reject every malformed
/// layout that the owning deserializer rejects. Both use the same borrowed
/// walker; only deserialization materializes `RepairSymbol` values.
pub fn validate_repair_trailer(bytes: &[u8]) -> SearchResult<RepairTrailerHeader> {
    visit_repair_trailer(bytes, |_, _| {})
}

/// Validate an admitted trailer length using a fixed-size read buffer.
///
/// Every payload byte participates in the CRC, including malformed records.
/// Format errors are deferred until the checksum is checked, matching the
/// borrowed validator's error precedence. I/O and checkpoint errors propagate
/// immediately. Callers must pin the source and check its metadata for changes;
/// this reader bounds consumption but cannot make a mutable file a snapshot.
pub(crate) fn validate_repair_trailer_reader(
    reader: &mut impl Read,
    len: u64,
    mut checkpoint: impl FnMut() -> SearchResult<()>,
) -> SearchResult<RepairTrailerHeader> {
    if len < 34 {
        return Err(trailer_corruption("repair trailer too short"));
    }
    let payload_len = len - TRAILER_CRC_BYTES as u64;
    let mut remaining = payload_len;
    let mut input = BufReader::with_capacity(STREAM_BUFFER_BYTES, reader.take(len));
    let mut checksum = crc32fast::Hasher::new();
    let mut prefix = [0_u8; FIXED_HEADER_BYTES];
    read_exact_with_checkpoint(&mut input, &mut prefix[..30], &mut checkpoint)?;
    checksum.update(&prefix[..30]);
    remaining -= 30;
    let header_len = if read_u16_le(&prefix, 4)? == 2 && payload_len >= FIXED_HEADER_BYTES as u64 {
        read_exact_with_checkpoint(&mut input, &mut prefix[30..], &mut checkpoint)?;
        checksum.update(&prefix[30..]);
        remaining -= (FIXED_HEADER_BYTES - 30) as u64;
        FIXED_HEADER_BYTES
    } else {
        30
    };
    let mut validated =
        parse_trailer_header(&prefix[..header_len], payload_len).map(|(header, _)| header);

    if let Ok(header) = validated {
        let mut symbol_count = 0_u64;
        while remaining > 0 {
            if remaining < LENGTH_PREFIX_BYTES as u64 {
                validated = Err(trailer_corruption(
                    "truncated repair symbol length prefix in trailer",
                ));
                break;
            }
            let mut symbol_prefix = [0_u8; LENGTH_PREFIX_BYTES];
            read_exact_with_checkpoint(&mut input, &mut symbol_prefix, &mut checkpoint)?;
            checksum.update(&symbol_prefix);
            remaining -= LENGTH_PREFIX_BYTES as u64;
            let symbol_len = u64::from(read_u32_le(&symbol_prefix, 4)?);
            if symbol_len > remaining {
                validated = Err(trailer_corruption(
                    "repair symbol extends past trailer payload",
                ));
                break;
            }
            consume_payload(&mut input, symbol_len, &mut checksum, &mut checkpoint)?;
            remaining -= symbol_len;
            symbol_count += 1;
        }
        if validated.is_ok() {
            validated = validate_symbol_count(header, symbol_count);
        }
    }

    // Even an invalid header or prefix must not bypass checksum validation.
    consume_payload(&mut input, remaining, &mut checksum, &mut checkpoint)?;
    let mut crc_bytes = [0_u8; TRAILER_CRC_BYTES];
    read_exact_with_checkpoint(&mut input, &mut crc_bytes, &mut checkpoint)?;
    if checksum.finalize() != u32::from_le_bytes(crc_bytes) {
        return Err(trailer_corruption("repair trailer crc mismatch"));
    }

    // The buffered reader was limited to `len`, so it cannot silently read
    // ahead into bytes appended beyond the admitted trailer.
    let reader = input.into_inner().into_inner();
    let mut extra = [0_u8; 1];
    loop {
        checkpoint()?;
        match reader.read(&mut extra) {
            Ok(0) => break,
            Ok(_) => return Err(trailer_corruption("repair trailer exceeds admitted length")),
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error.into()),
        }
    }
    validated
}

fn read_exact_with_checkpoint(
    reader: &mut impl Read,
    mut bytes: &mut [u8],
    checkpoint: &mut impl FnMut() -> SearchResult<()>,
) -> SearchResult<()> {
    while !bytes.is_empty() {
        checkpoint()?;
        match reader.read(bytes) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "repair trailer shortened during validation",
                )
                .into());
            }
            Ok(count) => bytes = &mut bytes[count..],
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error.into()),
        }
    }
    Ok(())
}

fn consume_payload(
    reader: &mut impl BufRead,
    mut remaining: u64,
    checksum: &mut crc32fast::Hasher,
    checkpoint: &mut impl FnMut() -> SearchResult<()>,
) -> SearchResult<()> {
    while remaining > 0 {
        checkpoint()?;
        let bytes = match reader.fill_buf() {
            Ok(bytes) if !bytes.is_empty() => bytes,
            Ok(_) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "repair trailer shortened during validation",
                )
                .into());
            }
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error.into()),
        };
        let count = usize::try_from(remaining.min(bytes.len() as u64))
            .map_err(|_| trailer_corruption("repair trailer payload overflows usize"))?;
        checksum.update(&bytes[..count]);
        reader.consume(count);
        remaining -= count as u64;
    }
    Ok(())
}

fn visit_repair_trailer(
    bytes: &[u8],
    mut visit_symbol: impl FnMut(u32, &[u8]),
) -> SearchResult<RepairTrailerHeader> {
    // Check for minimum V1 length (30 + 4 = 34 bytes)
    // V2 length is 38 + 4 = 42 bytes
    if bytes.len() < 34 {
        return Err(trailer_corruption("repair trailer too short"));
    }

    let payload_len = bytes
        .len()
        .checked_sub(TRAILER_CRC_BYTES)
        .ok_or_else(|| trailer_corruption("missing trailer crc"))?;
    let payload = &bytes[..payload_len];

    let expected_crc = read_u32_le(bytes, payload_len)?;
    let actual_crc = crc32fast::hash(payload);
    if actual_crc != expected_crc {
        return Err(trailer_corruption("repair trailer crc mismatch"));
    }

    let payload_bytes = u64::try_from(payload.len())
        .map_err(|_| trailer_corruption("repair trailer payload overflows u64"))?;
    let (header, mut cursor) = parse_trailer_header(payload, payload_bytes)?;
    let mut symbol_count = 0_u64;
    while cursor < payload.len() {
        if payload.len() - cursor < LENGTH_PREFIX_BYTES {
            return Err(trailer_corruption(
                "truncated repair symbol length prefix in trailer",
            ));
        }

        let esi = read_u32_le(payload, cursor)?;
        cursor = cursor
            .checked_add(4)
            .ok_or_else(|| trailer_corruption("repair symbol cursor overflow"))?;

        let symbol_len = usize::try_from(read_u32_le(payload, cursor)?)
            .map_err(|_| trailer_corruption("invalid repair symbol length"))?;
        cursor = cursor
            .checked_add(4)
            .ok_or_else(|| trailer_corruption("repair symbol cursor overflow"))?;

        let end = cursor
            .checked_add(symbol_len)
            .ok_or_else(|| trailer_corruption("repair symbol slice overflow"))?;
        if end > payload.len() {
            return Err(trailer_corruption(
                "repair symbol extends past trailer payload",
            ));
        }

        visit_symbol(esi, &payload[cursor..end]);
        symbol_count += 1;
        cursor = end;
    }

    validate_symbol_count(header, symbol_count)
}

fn parse_trailer_header(
    payload: &[u8],
    payload_bytes: u64,
) -> SearchResult<(RepairTrailerHeader, usize)> {
    if read_magic(payload, 0)? != REPAIR_TRAILER_MAGIC {
        return Err(trailer_corruption("invalid repair trailer magic"));
    }

    let version = read_u16_le(payload, 4)?;
    let (header, cursor) = match version {
        1 => {
            let h = RepairTrailerHeader {
                symbol_size: read_u32_le(payload, 6)?,
                k_source: read_u32_le(payload, 10)?,
                source_len: read_u64_le(payload, 14)?,
                source_crc32: read_u32_le(payload, 22)?,
                source_xxh3: 0, // V1 has no xxh3
                repair_symbol_count: read_u32_le(payload, 26)?,
            };
            (h, 30)
        }
        2 => {
            if payload_bytes < FIXED_HEADER_BYTES as u64 {
                return Err(trailer_corruption("repair trailer V2 too short"));
            }
            let h = RepairTrailerHeader {
                symbol_size: read_u32_le(payload, 6)?,
                k_source: read_u32_le(payload, 10)?,
                source_len: read_u64_le(payload, 14)?,
                source_crc32: read_u32_le(payload, 22)?,
                source_xxh3: read_u64_le(payload, 26)?,
                repair_symbol_count: read_u32_le(payload, 34)?,
            };
            (h, 38)
        }
        _ => return Err(trailer_corruption("unsupported repair trailer version")),
    };

    if header.symbol_size == 0 {
        return Err(trailer_corruption(
            "repair trailer symbol_size must be greater than zero",
        ));
    }
    if header.k_source == 0 && header.source_len > 0 {
        return Err(trailer_corruption(
            "repair trailer k_source must be greater than zero for non-empty payloads",
        ));
    }

    // Hostile-count hardening (bd-x7l7): every downstream decode allocation
    // is driven by the declared counts, so they must prove internally
    // consistent *before* any allocation happens. `k_source` must tile the
    // source exactly, and the aggregate repair payload must match the declared
    // symbol size/count. Individual record bounds are checked by each walker.
    if header.source_len > 0 {
        let expected_k = header.source_len.div_ceil(u64::from(header.symbol_size));
        if u64::from(header.k_source) != expected_k {
            return Err(trailer_corruption(
                "repair trailer k_source does not tile source_len",
            ));
        }
    }
    let per_symbol_bytes = u64::from(header.symbol_size)
        .checked_add(LENGTH_PREFIX_BYTES as u64)
        .ok_or_else(|| trailer_corruption("repair trailer symbol size overflows"))?;
    let cursor_bytes = u64::try_from(cursor)
        .map_err(|_| trailer_corruption("repair trailer cursor overflows u64"))?;
    let expected_payload_len = u64::from(header.repair_symbol_count)
        .checked_mul(per_symbol_bytes)
        .and_then(|symbols_bytes| cursor_bytes.checked_add(symbols_bytes))
        .ok_or_else(|| trailer_corruption("repair trailer declared size overflows"))?;
    if expected_payload_len != payload_bytes {
        return Err(trailer_corruption(
            "repair trailer byte size is inconsistent with declared counts",
        ));
    }

    Ok((header, cursor))
}

fn validate_symbol_count(
    header: RepairTrailerHeader,
    symbol_count: u64,
) -> SearchResult<RepairTrailerHeader> {
    if symbol_count != u64::from(header.repair_symbol_count) {
        return Err(trailer_corruption(
            "repair_symbol_count does not match payload",
        ));
    }

    Ok(header)
}

fn read_magic(bytes: &[u8], offset: usize) -> SearchResult<[u8; 4]> {
    let end = offset
        .checked_add(4)
        .ok_or_else(|| trailer_corruption("repair trailer offset overflow"))?;
    let slice = bytes
        .get(offset..end)
        .ok_or_else(|| trailer_corruption("repair trailer truncated"))?;
    let mut out = [0_u8; 4];
    out.copy_from_slice(slice);
    Ok(out)
}

fn read_u16_le(bytes: &[u8], offset: usize) -> SearchResult<u16> {
    let end = offset
        .checked_add(2)
        .ok_or_else(|| trailer_corruption("repair trailer offset overflow"))?;
    let slice = bytes
        .get(offset..end)
        .ok_or_else(|| trailer_corruption("repair trailer truncated"))?;
    let mut buf = [0_u8; 2];
    buf.copy_from_slice(slice);
    Ok(u16::from_le_bytes(buf))
}

fn read_u32_le(bytes: &[u8], offset: usize) -> SearchResult<u32> {
    let end = offset
        .checked_add(4)
        .ok_or_else(|| trailer_corruption("repair trailer offset overflow"))?;
    let slice = bytes
        .get(offset..end)
        .ok_or_else(|| trailer_corruption("repair trailer truncated"))?;
    let mut buf = [0_u8; 4];
    buf.copy_from_slice(slice);
    Ok(u32::from_le_bytes(buf))
}

fn read_u64_le(bytes: &[u8], offset: usize) -> SearchResult<u64> {
    let end = offset
        .checked_add(8)
        .ok_or_else(|| trailer_corruption("repair trailer offset overflow"))?;
    let slice = bytes
        .get(offset..end)
        .ok_or_else(|| trailer_corruption("repair trailer truncated"))?;
    let mut buf = [0_u8; 8];
    buf.copy_from_slice(slice);
    Ok(u64::from_le_bytes(buf))
}

fn trailer_corruption(detail: &str) -> SearchError {
    SearchError::IndexCorrupted {
        path: PathBuf::from("<repair-trailer>"),
        detail: detail.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use std::io::{self, Read, Write};

    use frankensearch_core::SearchError;

    use super::{
        RepairSymbol, RepairTrailerHeader, STREAM_BUFFER_BYTES, deserialize_repair_trailer,
        serialize_repair_trailer, validate_repair_trailer, validate_repair_trailer_reader,
        visit_repair_trailer, write_repair_trailer,
    };

    #[test]
    fn streaming_preserves_v2_wire_bytes_through_short_writes() {
        struct ShortWriter(Vec<u8>);

        impl Write for ShortWriter {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                let len = bytes.len().min(3);
                self.0.extend_from_slice(&bytes[..len]);
                Ok(len)
            }

            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        // Fixed V2 fixture, including the CRC of all preceding bytes. This
        // pins compatibility independently of the shared serialization code.
        let expected = [
            0x46, 0x53, 0x44, 0x52, 0x02, 0x00, 0x04, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00,
            0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0xef, 0xcd, 0xab, 0xef, 0xcd,
            0xab, 0x89, 0x67, 0x45, 0x23, 0x01, 0x02, 0x00, 0x00, 0x00, 0x0b, 0x00, 0x00, 0x00,
            0x04, 0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x00, 0x0c, 0x00, 0x00, 0x00, 0x04, 0x00,
            0x00, 0x00, 0x04, 0x05, 0x06, 0x07, 0xdb, 0xfa, 0x3f, 0x95,
        ];
        let (header, symbols, _) = trailer_fixture(2);
        let mut writer = ShortWriter(Vec::new());
        write_repair_trailer(&mut writer, &header, &symbols).expect("stream trailer");

        assert_eq!(writer.0, expected);
        assert_eq!(
            serialize_repair_trailer(&header, &symbols).expect("serialize trailer"),
            expected
        );
        assert_eq!(
            deserialize_repair_trailer(&expected).expect("decode fixture"),
            (header, symbols)
        );
    }

    #[test]
    fn streaming_propagates_write_errors_in_header_symbols_and_checksum() {
        struct FailingWriter {
            remaining: usize,
        }

        impl Write for FailingWriter {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                if self.remaining == 0 {
                    return Err(io::Error::new(io::ErrorKind::PermissionDenied, "injected"));
                }
                let len = bytes.len().min(self.remaining);
                self.remaining -= len;
                Ok(len)
            }

            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let (header, symbols, _) = trailer_fixture(2);
        for remaining in [0, 7, 38, 48, 62, 65] {
            let error = write_repair_trailer(&mut FailingWriter { remaining }, &header, &symbols)
                .expect_err("injected write error must propagate");
            assert!(matches!(
                error,
                SearchError::Io(error) if error.kind() == io::ErrorKind::PermissionDenied
            ));
        }
    }

    fn validate_streamed(bytes: &[u8]) -> frankensearch_core::SearchResult<RepairTrailerHeader> {
        let mut reader = bytes;
        validate_repair_trailer_reader(&mut reader, bytes.len() as u64, || Ok(()))
    }

    #[test]
    fn streaming_reader_accepts_legacy_and_variable_layouts_through_interrupted_short_reads() {
        struct ShortReader<'a> {
            bytes: &'a [u8],
            chunk: usize,
            interrupt: bool,
        }

        impl Read for ShortReader<'_> {
            fn read(&mut self, target: &mut [u8]) -> io::Result<usize> {
                self.interrupt = !self.interrupt;
                if self.interrupt {
                    return Err(io::ErrorKind::Interrupted.into());
                }
                let count = target.len().min(self.chunk).min(self.bytes.len());
                target[..count].copy_from_slice(&self.bytes[..count]);
                self.bytes = &self.bytes[count..];
                Ok(count)
            }
        }

        let (header, _, _) = trailer_fixture(2);
        let uneven = serialize_repair_trailer(
            &header,
            &[
                RepairSymbol {
                    esi: 11,
                    data: Vec::new(),
                },
                RepairSymbol {
                    esi: 12,
                    data: vec![4; 8],
                },
            ],
        )
        .unwrap();
        let mut fixtures = vec![trailer_fixture(1).2, trailer_fixture(2).2, uneven];
        for (symbol_size, source_len, k_source) in [
            (1, 0, 0),
            (u32::MAX, u64::from(u32::MAX).pow(2), u32::MAX),
        ] {
            fixtures.push(
                serialize_repair_trailer(
                    &RepairTrailerHeader {
                        symbol_size,
                        k_source,
                        source_len,
                        source_crc32: 0,
                        source_xxh3: 1,
                        repair_symbol_count: 0,
                    },
                    &[],
                )
                .unwrap(),
            );
        }
        for bytes in fixtures {
            let expected = validate_repair_trailer(&bytes).unwrap();
            for chunk in [1, 3, 7, 31, 64] {
                let mut reader = ShortReader {
                    bytes: &bytes,
                    chunk,
                    interrupt: false,
                };
                assert_eq!(
                    validate_repair_trailer_reader(&mut reader, bytes.len() as u64, || Ok(()))
                        .unwrap(),
                    expected
                );
                assert!(reader.bytes.is_empty());
            }
        }
    }

    fn large_trailer_fixture() -> (RepairTrailerHeader, Vec<u8>) {
        let symbol_size = u32::try_from(STREAM_BUFFER_BYTES * 3 + 17).unwrap();
        let header = RepairTrailerHeader {
            symbol_size,
            k_source: 1,
            source_len: 1,
            source_crc32: 3,
            source_xxh3: 7,
            repair_symbol_count: 1,
        };
        let bytes = serialize_repair_trailer(
            &header,
            &[RepairSymbol {
                esi: 1,
                data: vec![0xAB; usize::try_from(symbol_size).unwrap()],
            }],
        )
        .unwrap();
        (header, bytes)
    }

    struct ObservedReader<'a> {
        bytes: &'a [u8],
        consumed: &'a std::cell::Cell<usize>,
        max_request: usize,
    }

    impl Read for ObservedReader<'_> {
        fn read(&mut self, target: &mut [u8]) -> io::Result<usize> {
            self.max_request = self.max_request.max(target.len());
            let count = target.len().min(self.bytes.len());
            target[..count].copy_from_slice(&self.bytes[..count]);
            self.bytes = &self.bytes[count..];
            self.consumed.set(self.consumed.get() + count);
            Ok(count)
        }
    }

    #[test]
    fn streaming_reader_bounds_reads_and_checks_large_symbol_tails() {
        let (header, mut bytes) = large_trailer_fixture();
        let consumed = std::cell::Cell::new(0);
        let mut reader = ObservedReader {
            bytes: &bytes,
            consumed: &consumed,
            max_request: 0,
        };
        assert_eq!(
            validate_repair_trailer_reader(&mut reader, bytes.len() as u64, || Ok(())).unwrap(),
            header
        );
        assert_eq!(consumed.get(), bytes.len());
        assert!(reader.max_request <= STREAM_BUFFER_BYTES);

        let tail = bytes.len() - 5;
        bytes[tail] ^= 1;
        assert_matching_validation_error(&bytes, "crc mismatch");
    }

    #[test]
    fn streaming_reader_checkpoints_cancel_before_consuming_the_payload() {
        let (_, bytes) = large_trailer_fixture();
        let consumed = std::cell::Cell::new(0);
        let mut reader = ObservedReader {
            bytes: &bytes,
            consumed: &consumed,
            max_request: 0,
        };
        let error = validate_repair_trailer_reader(&mut reader, bytes.len() as u64, || {
            if consumed.get() >= STREAM_BUFFER_BYTES {
                return Err(SearchError::Cancelled {
                    phase: "repair-witness".to_owned(),
                    reason: "injected cancellation".to_owned(),
                });
            }
            Ok(())
        })
        .unwrap_err();
        assert!(matches!(error, SearchError::Cancelled { .. }));
        assert_eq!(consumed.get(), STREAM_BUFFER_BYTES);
        assert!(!reader.bytes.is_empty());
    }

    #[test]
    fn streaming_reader_rejects_length_changes_and_propagates_io_failures() {
        struct FailingReader<'a> {
            bytes: &'a [u8],
            remaining: usize,
        }

        impl Read for FailingReader<'_> {
            fn read(&mut self, target: &mut [u8]) -> io::Result<usize> {
                if self.remaining == 0 {
                    return Err(io::Error::new(io::ErrorKind::PermissionDenied, "injected"));
                }
                let count = target.len().min(self.remaining).min(self.bytes.len());
                target[..count].copy_from_slice(&self.bytes[..count]);
                self.bytes = &self.bytes[count..];
                self.remaining -= count;
                Ok(count)
            }
        }

        let (_, _, bytes) = trailer_fixture(2);
        for remaining in [0, 7, 38, 48, 62, 65] {
            let error = validate_repair_trailer_reader(
                &mut FailingReader {
                    bytes: &bytes,
                    remaining,
                },
                bytes.len() as u64,
                || Ok(()),
            )
            .unwrap_err();
            assert!(matches!(
                error,
                SearchError::Io(error) if error.kind() == io::ErrorKind::PermissionDenied
            ));
        }
        let len = bytes.len() as u64;
        let mut appended = bytes.clone();
        appended.push(0);
        let error =
            validate_repair_trailer_reader(&mut appended.as_slice(), len, || Ok(())).unwrap_err();
        assert!(error.to_string().contains("exceeds admitted length"));
        let error = validate_repair_trailer_reader(&mut bytes.as_slice(), len + 1, || Ok(()))
            .unwrap_err();
        assert!(matches!(
            error,
            SearchError::Io(error) if error.kind() == io::ErrorKind::UnexpectedEof
        ));
    }

    fn refresh_trailer_crc(bytes: &mut [u8]) {
        let payload_len = bytes.len() - 4;
        let checksum = crc32fast::hash(&bytes[..payload_len]);
        bytes[payload_len..].copy_from_slice(&checksum.to_le_bytes());
    }

    fn trailer_fixture(version: u16) -> (RepairTrailerHeader, Vec<RepairSymbol>, Vec<u8>) {
        let mut header = RepairTrailerHeader {
            symbol_size: 4,
            k_source: 2,
            source_len: 7,
            source_crc32: 0xABCD_EF01,
            source_xxh3: 0x0123_4567_89AB_CDEF,
            repair_symbol_count: 2,
        };
        let symbols = vec![
            RepairSymbol {
                esi: 11,
                data: vec![1, 2, 3, 0],
            },
            RepairSymbol {
                esi: 12,
                data: vec![4, 5, 6, 7],
            },
        ];
        let mut encoded = serialize_repair_trailer(&header, &symbols).unwrap();
        if version == 1 {
            encoded[4..6].copy_from_slice(&version.to_le_bytes());
            encoded.drain(26..34);
            refresh_trailer_crc(&mut encoded);
            header.source_xxh3 = 0;
        }
        (header, symbols, encoded)
    }

    fn assert_matching_validation_error(bytes: &[u8], expected_detail: &str) {
        let borrowed = validate_repair_trailer(bytes).expect_err("validation must reject");
        let streamed = validate_streamed(bytes).expect_err("stream validation must reject");
        assert_eq!(streamed.to_string(), borrowed.to_string());
        let owned = deserialize_repair_trailer(bytes).expect_err("deserialization must reject");
        match (borrowed, owned) {
            (
                frankensearch_core::SearchError::IndexCorrupted {
                    path: borrowed_path,
                    detail: borrowed_detail,
                },
                frankensearch_core::SearchError::IndexCorrupted {
                    path: owned_path,
                    detail: owned_detail,
                },
            ) => {
                assert_eq!(borrowed_path, owned_path);
                assert_eq!(borrowed_detail, owned_detail);
                assert!(
                    borrowed_detail.contains(expected_detail),
                    "expected {expected_detail:?}, got {borrowed_detail:?}"
                );
            }
            (borrowed, owned) => panic!("unexpected errors: {borrowed:?}, {owned:?}"),
        }
    }

    #[test]
    fn borrowed_trailer_walk_visits_original_payload_slices() {
        for version in [1, 2] {
            let (header, symbols, encoded) = trailer_fixture(version);
            let mut cursor = if version == 1 { 30 } else { 38 };
            let mut visited = 0;
            let checked = visit_repair_trailer(&encoded, |esi, data| {
                let expected = &symbols[visited];
                assert_eq!(esi, expected.esi);
                assert_eq!(data, expected.data.as_slice());
                let end = cursor + 8 + data.len();
                assert!(
                    std::ptr::eq(data, &encoded[cursor + 8..end]),
                    "validation must borrow the serialized payload, not copy it"
                );
                cursor = end;
                visited += 1;
            })
            .unwrap();
            assert_eq!(checked, header);
            assert_eq!(visited, symbols.len());
            assert_eq!(validate_repair_trailer(&encoded).unwrap(), header);
            assert_eq!(
                deserialize_repair_trailer(&encoded).unwrap(),
                (header, symbols)
            );
        }
    }

    #[test]
    fn borrowed_trailer_validation_preserves_corruption_errors() {
        for version in [1, 2] {
            let (_, _, encoded) = trailer_fixture(version);
            let header_len = if version == 1 { 30 } else { 38 };
            let count_offset = header_len - 4;
            for (offset, value, detail) in [
                (6, 0, "symbol_size"),
                (10, 0, "k_source"),
                (10, 1, "does not tile"),
                (10, u32::MAX, "does not tile"),
                (count_offset, 1, "byte size"),
                (count_offset, u32::MAX, "byte size"),
                (header_len + 4, u32::MAX, "repair symbol"),
                (header_len + 4, 15, "length prefix"),
                (header_len + 4, 16, "repair_symbol_count"),
                (header_len + 16, 0, "length prefix"),
                (header_len + 16, 5, "past trailer"),
            ] {
                let mut malformed = encoded.clone();
                malformed[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
                refresh_trailer_crc(&mut malformed);
                assert_matching_validation_error(&malformed, detail);
            }
            let mut bad_magic = encoded.clone();
            bad_magic[0] ^= 1;
            refresh_trailer_crc(&mut bad_magic);
            assert_matching_validation_error(&bad_magic, "magic");

            let mut future = encoded.clone();
            future[4..6].copy_from_slice(&99_u16.to_le_bytes());
            refresh_trailer_crc(&mut future);
            assert_matching_validation_error(&future, "version");

            let mut huge_source = encoded.clone();
            huge_source[14..22].copy_from_slice(&u64::MAX.to_le_bytes());
            refresh_trailer_crc(&mut huge_source);
            assert_matching_validation_error(&huge_source, "does not tile");

            let mut bad_crc = encoded;
            bad_crc[header_len + 8] ^= 1;
            assert_matching_validation_error(&bad_crc, "crc mismatch");
        }
    }

    #[test]
    fn borrowed_trailer_validation_checks_every_truncation_boundary() {
        for version in [1, 2] {
            let (_, _, encoded) = trailer_fixture(version);
            for end in 0..encoded.len() {
                assert_matching_validation_error(&encoded[..end], "");
            }
            // Recompute the checksum so truncation cannot hide behind a CRC
            // failure: header, length-prefix and payload admission still run.
            for end in 0..encoded.len() - 4 {
                let mut truncated = encoded[..end].to_vec();
                let checksum = crc32fast::hash(&truncated);
                truncated.extend_from_slice(&checksum.to_le_bytes());
                assert_matching_validation_error(&truncated, "");
            }
            let mut trailing = encoded[..encoded.len() - 4].to_vec();
            trailing.extend_from_slice(&[0; 5]);
            refresh_trailer_crc(&mut trailing);
            assert_matching_validation_error(&trailing, "byte size");
        }
    }

    #[test]
    fn borrowed_trailer_validation_accepts_empty_and_large_source_boundaries() {
        for (symbol_size, source_len, k_source) in [
            (1, 0, 0),
            (4, 7, 2),
            (u32::MAX, u64::from(u32::MAX).pow(2), u32::MAX),
        ] {
            let header = RepairTrailerHeader {
                symbol_size,
                k_source,
                source_len,
                source_crc32: 0,
                source_xxh3: 1,
                repair_symbol_count: 0,
            };
            let encoded = serialize_repair_trailer(&header, &[]).unwrap();
            assert_eq!(validate_repair_trailer(&encoded).unwrap(), header);
            assert_eq!(
                deserialize_repair_trailer(&encoded).unwrap(),
                (header, Vec::new())
            );
        }
    }

    #[test]
    fn borrowed_trailer_validation_preserves_variable_length_layouts() {
        let (header, _, _) = trailer_fixture(2);
        let symbols = vec![
            RepairSymbol {
                esi: 11,
                data: Vec::new(),
            },
            RepairSymbol {
                esi: 12,
                data: vec![4; 8],
            },
        ];
        // Existing admission constrains the aggregate declared byte size and
        // every prefix's bounds/count. Keep its treatment of uneven payload
        // lengths identical in the validation and recovery paths.
        let encoded = serialize_repair_trailer(&header, &symbols).unwrap();
        assert_eq!(validate_repair_trailer(&encoded).unwrap(), header);
        assert_eq!(
            deserialize_repair_trailer(&encoded).unwrap(),
            (header, symbols)
        );
    }

    #[test]
    fn trailer_roundtrip() {
        let header = RepairTrailerHeader {
            symbol_size: 4,
            k_source: 2,
            source_len: 7,
            source_crc32: 0xABCD_EF01,
            source_xxh3: 0,
            repair_symbol_count: 2,
        };
        let symbols = vec![
            RepairSymbol {
                esi: 11,
                data: vec![1, 2, 3, 0],
            },
            RepairSymbol {
                esi: 12,
                data: vec![4, 5, 6, 7],
            },
        ];

        let encoded = serialize_repair_trailer(&header, &symbols).expect("serialize");
        let (decoded_header, decoded_symbols) =
            deserialize_repair_trailer(&encoded).expect("deserialize");

        assert_eq!(decoded_header, header);
        assert_eq!(decoded_symbols, symbols);
    }

    #[test]
    fn crc_mismatch_is_rejected() {
        let header = RepairTrailerHeader {
            symbol_size: 4096,
            k_source: 1,
            source_len: 16,
            source_crc32: 7,
            source_xxh3: 0,
            repair_symbol_count: 1,
        };
        let symbols = vec![RepairSymbol {
            esi: 1,
            data: vec![9, 9, 9],
        }];

        let mut encoded = serialize_repair_trailer(&header, &symbols).expect("serialize");
        encoded[10] ^= 0xFF;
        assert!(deserialize_repair_trailer(&encoded).is_err());
    }

    #[test]
    fn corrupt_magic_is_rejected() {
        let header = RepairTrailerHeader {
            symbol_size: 256,
            k_source: 1,
            source_len: 16,
            source_crc32: 7,
            source_xxh3: 0,
            repair_symbol_count: 1,
        };
        let symbols = vec![RepairSymbol {
            esi: 1,
            data: vec![0; 256],
        }];
        let mut encoded = serialize_repair_trailer(&header, &symbols).expect("serialize");
        // Overwrite magic bytes and fix CRC.
        encoded[0] = b'X';
        encoded[1] = b'Y';
        encoded[2] = b'Z';
        encoded[3] = b'W';
        // Fix the CRC at the end.
        let payload_len = encoded.len() - 4;
        let new_crc = crc32fast::hash(&encoded[..payload_len]);
        encoded[payload_len..].copy_from_slice(&new_crc.to_le_bytes());
        let err = deserialize_repair_trailer(&encoded).unwrap_err();
        assert!(err.to_string().contains("magic"), "error: {err}");
    }

    #[test]
    fn future_version_is_rejected() {
        let header = RepairTrailerHeader {
            symbol_size: 256,
            k_source: 1,
            source_len: 16,
            source_crc32: 7,
            source_xxh3: 0,
            repair_symbol_count: 1,
        };
        let symbols = vec![RepairSymbol {
            esi: 1,
            data: vec![0; 256],
        }];
        let mut encoded = serialize_repair_trailer(&header, &symbols).expect("serialize");
        // Overwrite version (bytes 4..6) to version 99.
        encoded[4..6].copy_from_slice(&99_u16.to_le_bytes());
        // Fix CRC.
        let payload_len = encoded.len() - 4;
        let new_crc = crc32fast::hash(&encoded[..payload_len]);
        encoded[payload_len..].copy_from_slice(&new_crc.to_le_bytes());
        let err = deserialize_repair_trailer(&encoded).unwrap_err();
        assert!(
            err.to_string().contains("version"),
            "error should mention version: {err}"
        );
    }

    #[test]
    fn truncated_trailer_is_rejected() {
        // A trailer that's too short to contain even the fixed header + CRC.
        let too_short = vec![0_u8; 10];
        assert!(deserialize_repair_trailer(&too_short).is_err());
    }

    #[test]
    fn symbol_count_mismatch_is_rejected() {
        let header = RepairTrailerHeader {
            symbol_size: 256,
            k_source: 1,
            source_len: 16,
            source_crc32: 7,
            source_xxh3: 0,
            repair_symbol_count: 2, // claims 2 symbols
        };
        // Only provide 1 symbol — serialize should fail.
        let symbols = vec![RepairSymbol {
            esi: 1,
            data: vec![0; 256],
        }];
        let err = serialize_repair_trailer(&header, &symbols).unwrap_err();
        assert!(
            err.to_string().contains("repair_symbol_count"),
            "error: {err}"
        );
        let mut streamed = Vec::new();
        let stream_error = write_repair_trailer(&mut streamed, &header, &symbols)
            .expect_err("stream must reject the same invalid header");
        assert_eq!(stream_error.to_string(), err.to_string());
        assert!(streamed.is_empty(), "validate counts before writing bytes");
    }

    #[test]
    fn zero_symbol_size_is_rejected() {
        let header = RepairTrailerHeader {
            symbol_size: 0,
            k_source: 1,
            source_len: 16,
            source_crc32: 7,
            source_xxh3: 0,
            repair_symbol_count: 1,
        };
        let symbols = vec![RepairSymbol {
            esi: 1,
            data: vec![9, 9, 9],
        }];
        let encoded = serialize_repair_trailer(&header, &symbols).expect("serialize");
        let err = deserialize_repair_trailer(&encoded).expect_err("must fail");
        assert!(
            err.to_string().contains("symbol_size"),
            "error should mention symbol_size: {err}"
        );
    }

    #[test]
    fn empty_symbols_roundtrip() {
        let header = RepairTrailerHeader {
            symbol_size: 256,
            k_source: 1,
            source_len: 100,
            source_crc32: 42,
            source_xxh3: 0,
            repair_symbol_count: 0,
        };
        let symbols: Vec<RepairSymbol> = Vec::new();
        let encoded = serialize_repair_trailer(&header, &symbols).expect("serialize empty");
        let (decoded_header, decoded_symbols) =
            deserialize_repair_trailer(&encoded).expect("deserialize empty");
        assert_eq!(decoded_header, header);
        assert!(decoded_symbols.is_empty());
    }

    #[test]
    fn zero_k_source_with_nonzero_source_len_is_rejected() {
        let header = RepairTrailerHeader {
            symbol_size: 256,
            k_source: 0,
            source_len: 16,
            source_crc32: 7,
            source_xxh3: 0,
            repair_symbol_count: 1,
        };
        let symbols = vec![RepairSymbol {
            esi: 1,
            data: vec![0; 256],
        }];
        let encoded = serialize_repair_trailer(&header, &symbols).expect("serialize");
        let err = deserialize_repair_trailer(&encoded).expect_err("must fail");
        assert!(
            err.to_string().contains("k_source"),
            "error should mention k_source: {err}"
        );
    }

    #[test]
    fn zero_k_source_with_zero_source_len_is_accepted() {
        let header = RepairTrailerHeader {
            symbol_size: 256,
            k_source: 0,
            source_len: 0,
            source_crc32: crc32fast::hash(&[]),
            source_xxh3: 0,
            repair_symbol_count: 0,
        };
        let symbols: Vec<RepairSymbol> = Vec::new();
        let encoded = serialize_repair_trailer(&header, &symbols).expect("serialize");
        let (decoded_header, decoded_symbols) =
            deserialize_repair_trailer(&encoded).expect("deserialize");
        assert_eq!(decoded_header, header);
        assert!(decoded_symbols.is_empty());
    }

    #[test]
    fn large_symbol_data_roundtrips() {
        let header = RepairTrailerHeader {
            symbol_size: 4096,
            k_source: 1,
            source_len: 4096,
            source_crc32: 0xDEAD_BEEF,
            source_xxh3: 0,
            repair_symbol_count: 1,
        };
        let large_data = vec![0xAB_u8; 4096];
        let symbols = vec![RepairSymbol {
            esi: 1_000_000,
            data: large_data.clone(),
        }];
        let encoded = serialize_repair_trailer(&header, &symbols).expect("serialize");
        let (decoded_header, decoded_symbols) =
            deserialize_repair_trailer(&encoded).expect("deserialize");
        assert_eq!(decoded_header, header);
        assert_eq!(decoded_symbols.len(), 1);
        assert_eq!(decoded_symbols[0].esi, 1_000_000);
        assert_eq!(decoded_symbols[0].data, large_data);
    }

    #[test]
    fn sidecar_path_convention() {
        use crate::file_protector::FileProtector;
        use std::path::PathBuf;

        let fsvi = std::path::Path::new("/data/search/vector.fast.fsvi");
        assert_eq!(
            FileProtector::sidecar_path(fsvi),
            PathBuf::from("/data/search/vector.fast.fsvi.fec")
        );

        let idx = std::path::Path::new("/data/tantivy/segment.idx");
        assert_eq!(
            FileProtector::sidecar_path(idx),
            PathBuf::from("/data/tantivy/segment.idx.fec")
        );
    }
}
