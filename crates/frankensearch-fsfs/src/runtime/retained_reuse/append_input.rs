//! Bounded, all-or-error JSONL admission for retained-generation append.
//!
//! Input is consumed once in fixed-size chunks. Only the current record and
//! the final body for each ID survive; there is no whole-input String or Vec
//! of lines. Every record is validated, ordinary duplicates remain last-write-wins,
//! and ordinary append canonicalizes each final body once before publication
//! ownership is acquired. Its lexical text preserves the whole document while
//! embedding text follows the ordinary indexer's bounded input policy. Native
//! append retains complete prepared source fields without canonicalization;
//! complete native source inventories refuse duplicate IDs.
//! These are payload/work limits, not a process-wide RSS cap.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::{self, Read};

use asupersync::Cx;
use asupersync::io::{AsyncRead, AsyncReadExt};
use frankensearch_core::{
    Canonicalizer, DefaultCanonicalizer, IndexableDocument, SearchError, SearchResult,
};
use serde::Deserialize;

use super::{FsfsRuntime, retained_search_checkpoint};
use crate::runtime::LEXICAL_CANONICALIZER;

#[derive(Debug, PartialEq, Eq)]
pub(in crate::runtime) struct AppendDocument {
    pub(in crate::runtime) embedding_text: String,
    pub(in crate::runtime) lexical_text: String,
}

const READ_CHUNK_BYTES: usize = 64 * 1024;
const INPUT_LIMITS: InputLimits = InputLimits {
    wire_bytes: 256 * 1024 * 1024,
    record_bytes: 16 * 1024 * 1024,
    retained_bytes: 64 * 1024 * 1024,
    documents: crate::adapters::cli::MAX_EXPORT_PAGE_DOCUMENTS,
};
pub(in crate::runtime) const NATIVE_INVENTORY_MAX_BYTES: usize = INPUT_LIMITS.retained_bytes;
pub(in crate::runtime) const NATIVE_INVENTORY_MAX_DOCUMENTS: u64 = INPUT_LIMITS.documents as u64;

#[derive(Clone, Copy)]
struct InputLimits {
    // Includes delimiters, ignored fields, blank lines and superseded records.
    wire_bytes: usize,
    // Encoded record bytes, excluding LF but including an optional CR.
    record_bytes: usize,
    // Sum of ID/body lengths, then IDs and both canonical text representations.
    retained_bytes: usize,
    // Distinct IDs, not the number of updates received for those IDs.
    documents: usize,
}

fn input_error(location: impl Into<String>, reason: impl Into<String>) -> SearchError {
    SearchError::InvalidConfig {
        field: "append_batch.input".to_owned(),
        value: location.into(),
        reason: reason.into(),
    }
}

fn limit_error(location: impl Into<String>, name: &str, limit: usize) -> SearchError {
    input_error(
        location,
        format!("append input exceeds the {name} limit ({limit}); the batch was not applied"),
    )
}

fn valid_document_id(id: &str) -> bool {
    !id.trim().is_empty() && !id.contains('\0') && id.len() <= usize::from(u16::MAX)
}

pub(in crate::runtime) fn inventory_export_error(reason: &str) -> SearchError {
    SearchError::InvalidConfig {
        field: "fsfs.authority.export".to_owned(),
        value: "source".to_owned(),
        reason: reason.to_owned(),
    }
}

/// Preflight every record against the replacement input limits before making
/// any JSONL available to the caller. Count escaping and line terminators in
/// the output budget and reserve the complete, validated stream only once.
pub(in crate::runtime) fn encode_native_inventory(
    cx: &Cx,
    documents: &[IndexableDocument],
    max_bytes: usize,
) -> SearchResult<Vec<u8>> {
    if documents.len() > INPUT_LIMITS.documents {
        return Err(inventory_export_error(
            "source exceeds the inventory document limit",
        ));
    }
    let limit = max_bytes.min(NATIVE_INVENTORY_MAX_BYTES);
    let mut ids = BTreeSet::new();
    let mut total = 0_usize;
    for document in documents {
        retained_search_checkpoint(cx)?;
        if !valid_document_id(&document.id) || !ids.insert(document.id.as_str()) {
            return Err(inventory_export_error(
                "inventory document IDs must be valid and unique",
            ));
        }
        let mut size = EncodedSize {
            bytes: 0,
            limit: INPUT_LIMITS.record_bytes,
        };
        serde_json::to_writer(&mut size, document)
            .map_err(|_| inventory_export_error("source exceeds the encoded record byte limit"))?;
        total = total
            .checked_add(size.bytes + 1)
            .filter(|&bytes| bytes <= limit)
            .ok_or_else(|| inventory_export_error("source exceeds the encoded inventory byte limit"))?;
    }

    let mut output = Vec::new();
    output
        .try_reserve_exact(total)
        .map_err(|_| inventory_export_error("could not reserve the validated inventory output"))?;
    for document in documents {
        retained_search_checkpoint(cx)?;
        serde_json::to_writer(&mut output, document).map_err(|error| SearchError::SubsystemError {
            subsystem: "fsfs.authority.export.encode",
            source: Box::new(error),
        })?;
        output.push(b'\n');
    }
    retained_search_checkpoint(cx)?;
    Ok(output)
}

/// Read explicit bodies without interpreting IDs as source paths. Both file
/// and stdin inputs obey the same admission limits and atomicity contract.
/// Named files must be regular files; Unix opens stay nonblocking until that
/// has been verified on the descriptor, so a FIFO cannot strand admission.
/// Linux pipe stdin uses an independently opened nonblocking descriptor and
/// cancellable waits. Other stdin kinds retain the owning-lane read contract;
/// no reader task is detached and inherited descriptor flags are never changed.
pub(in crate::runtime) async fn read_append_documents(
    cx: &Cx,
    runtime: &FsfsRuntime,
) -> SearchResult<BTreeMap<String, AppendDocument>> {
    read_documents_with(
        cx,
        runtime,
        AppendInput::new(INPUT_LIMITS),
        AppendInput::finish,
    )
    .await
}

/// Read final native source edits. A missing document denotes an explicit deletion.
///
/// Native records contain `id`, `content` (or its `text` alias), optional `title`
/// and string-valued `metadata`. Unknown or duplicate fields are refused. The
/// final complete record for each ID replaces all previous fields in append mode;
/// a complete source inventory instead refuses duplicate IDs. Empty content is
/// valid for zero-signal and title/metadata-only documents. No canonicalizer,
/// input truncation, title concatenation, model or index is involved here.
/// The retained limit counts the serialized complete documents, including IDs,
/// titles, metadata and escaping. Transport and wire/record/ID limits are shared
/// with ordinary append, and every overwritten record is still validated.
/// In mutation mode each record adds an `op` tag. A delete retains only its
/// ID, and whichever valid edit appears last for an ID determines its result.
pub(in crate::runtime) async fn read_native_append_edits(
    cx: &Cx,
    runtime: &FsfsRuntime,
) -> SearchResult<BTreeMap<String, Option<IndexableDocument>>> {
    let input = AppendInput {
        format: if runtime.cli_input.authority_mutations {
            AppendFormat::Mutations
        } else {
            AppendFormat::Native
        },
        reject_duplicate_ids: runtime.cli_input.authority_replace_source,
        ..AppendInput::new(INPUT_LIMITS)
    };
    read_documents_with(cx, runtime, input, AppendInput::finish_native).await
}

async fn read_documents_with<T>(
    cx: &Cx,
    runtime: &FsfsRuntime,
    input: AppendInput,
    finish: fn(AppendInput, &Cx) -> SearchResult<T>,
) -> SearchResult<T> {
    retained_search_checkpoint(cx)?;
    if let Some(path) = runtime.cli_input.input_file.as_ref() {
        let mut file = open_append_file(cx, path).await?;
        read_async(cx, &mut file, input, finish).await
    } else {
        let stdin = io::stdin();
        #[cfg(target_os = "linux")]
        if let Some(mut pipe) = open_nonblocking_pipe(cx, &stdin)? {
            return read_nonblocking(cx, &mut pipe, input, finish).await;
        }
        read_sync(cx, &mut stdin.lock(), input, finish)
    }
}

async fn open_append_file(cx: &Cx, path: &std::path::Path) -> SearchResult<asupersync::fs::File> {
    let file_error = |reason: String| SearchError::InvalidConfig {
        field: "cli.append_batch.file".to_owned(),
        value: path.display().to_string(),
        reason,
    };
    let nonregular = || {
        file_error(
            "--file requires a regular file; pipe JSONL through stdin for streaming input"
                .to_owned(),
        )
    };
    retained_search_checkpoint(cx)?;
    let observed = asupersync::fs::metadata(path)
        .await
        .map_err(|error| file_error(format!("cannot inspect the --file input: {error}")))?;
    retained_search_checkpoint(cx)?;
    if !observed.is_file() {
        return Err(nonregular());
    }
    let options = asupersync::fs::OpenOptions::new().read(true);
    // Metadata alone is insufficient: a regular file can be replaced by a
    // FIFO before open. These flags also avoid acquiring a controlling tty.
    #[cfg(unix)]
    let options = options.custom_flags(libc::O_NONBLOCK | libc::O_NOCTTY);
    let file = options
        .open(path)
        .await
        .map_err(|error| file_error(format!("cannot open the --file input: {error}")))?;
    retained_search_checkpoint(cx)?;
    let opened = file
        .metadata()
        .await
        .map_err(|error| file_error(format!("cannot inspect the opened --file input: {error}")))?;
    retained_search_checkpoint(cx)?;
    if !opened.is_file() {
        return Err(nonregular());
    }
    Ok(file)
}

/// Linux procfs creates a separate open file description for a pipe. `dup`
/// would share NONBLOCK with the caller (and possibly its shell), while
/// reopening a regular file would lose the caller's current file offset.
/// Restrict this transport to pipes and keep the original descriptor alive.
#[cfg(target_os = "linux")]
fn open_nonblocking_pipe(
    cx: &Cx,
    source: &impl std::os::fd::AsFd,
) -> SearchResult<Option<std::fs::File>> {
    use rustix::fs::{FileType, Mode, OFlags, fstat, open};
    use std::os::fd::AsRawFd;

    retained_search_checkpoint(cx)?;
    let original = fstat(source).map_err(io::Error::from)?;
    if FileType::from_raw_mode(original.st_mode) != FileType::Fifo {
        return Ok(None);
    }
    let path = format!("/proc/self/fd/{}", source.as_fd().as_raw_fd());
    let pipe = open(
        path.as_str(),
        OFlags::RDONLY | OFlags::NONBLOCK | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .map_err(|error| SearchError::InvalidConfig {
        field: "cli.append_batch.stdin".to_owned(),
        value: "pipe".to_owned(),
        reason: format!(
            "cannot open cancellable pipe input through /proc/self/fd: {error}; save the JSONL to a regular file and pass --file"
        ),
    })?;
    let opened = fstat(&pipe).map_err(io::Error::from)?;
    if FileType::from_raw_mode(opened.st_mode) != FileType::Fifo
        || (original.st_dev, original.st_ino) != (opened.st_dev, opened.st_ino)
    {
        return Err(input_error(
            "stdin",
            "pipe identity changed during admission",
        ));
    }
    retained_search_checkpoint(cx)?;
    Ok(Some(std::fs::File::from(pipe)))
}

#[cfg(target_os = "linux")]
async fn read_nonblocking<T>(
    cx: &Cx,
    reader: &mut std::fs::File,
    mut input: AppendInput,
    finish: fn(AppendInput, &Cx) -> SearchResult<T>,
) -> SearchResult<T> {
    retained_search_checkpoint(cx)?;
    let mut buffer = vec![0_u8; READ_CHUNK_BYTES];
    loop {
        retained_search_checkpoint(cx)?;
        let read = reader.read(&mut buffer);
        retained_search_checkpoint(cx)?;
        let count = match read {
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                asupersync::time::sleep(cx.now(), std::time::Duration::from_millis(25)).await;
                continue;
            }
            other => other?,
        };
        if count == 0 {
            return finish(input, cx);
        }
        input.push(cx, &buffer[..count])?;
    }
}

async fn read_async<R: AsyncRead + Unpin, T>(
    cx: &Cx,
    reader: &mut R,
    mut input: AppendInput,
    finish: fn(AppendInput, &Cx) -> SearchResult<T>,
) -> SearchResult<T> {
    retained_search_checkpoint(cx)?;
    let mut buffer = vec![0_u8; READ_CHUNK_BYTES];
    loop {
        retained_search_checkpoint(cx)?;
        let read = AsyncReadExt::read(reader, &mut buffer).await;
        // A successful (including EOF) read must not publish cancelled input.
        retained_search_checkpoint(cx)?;
        let count = match read {
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            other => other?,
        };
        if count == 0 {
            return finish(input, cx);
        }
        input.push(cx, &buffer[..count])?;
    }
}

fn read_sync<R: Read, T>(
    cx: &Cx,
    reader: &mut R,
    mut input: AppendInput,
    finish: fn(AppendInput, &Cx) -> SearchResult<T>,
) -> SearchResult<T> {
    retained_search_checkpoint(cx)?;
    let mut buffer = vec![0_u8; READ_CHUNK_BYTES];
    loop {
        retained_search_checkpoint(cx)?;
        let read = reader.read(&mut buffer);
        retained_search_checkpoint(cx)?;
        let count = match read {
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            other => other?,
        };
        if count == 0 {
            return finish(input, cx);
        }
        input.push(cx, &buffer[..count])?;
    }
}

struct AppendInput {
    limits: InputLimits,
    line: Vec<u8>,
    line_number: usize,
    wire_bytes: usize,
    retained_bytes: usize,
    documents: BTreeMap<String, AppendRecord>,
    format: AppendFormat,
    reject_duplicate_ids: bool,
}

#[derive(Clone, Copy)]
enum AppendFormat {
    Text,
    Native,
    Mutations,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NativeDocument {
    id: String,
    #[serde(alias = "text")]
    content: String,
    title: Option<String>,
    #[serde(default)]
    metadata: HashMap<String, String>,
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "lowercase", deny_unknown_fields)]
enum NativeMutation {
    Upsert(NativeDocument),
    Delete { id: String },
}

enum AppendRecord {    Text(String),
    Delete,
    Native {
        document: IndexableDocument,
        encoded_bytes: usize,
    },
}

impl AppendRecord {
    fn native(
        value: NativeDocument,
        line_number: usize,
        limit: usize,
    ) -> SearchResult<(String, Self)> {
        let document = IndexableDocument {
            id: value.id,
            content: value.content,
            title: value.title,
            metadata: value.metadata,
        };
        let mut size = EncodedSize { bytes: 0, limit };
        serde_json::to_writer(&mut size, &document).map_err(|_| {
            limit_error(
                format!("line {line_number}"),
                "retained-payload-byte",
                limit,
            )
        })?;
        Ok((
            document.id.clone(),
            Self::Native {
                document,
                encoded_bytes: size.bytes,
            },
        ))
    }

    fn retained_bytes(&self, id: &str) -> SearchResult<usize> {
        match self {
            Self::Delete => Ok(id.len()),
            Self::Text(text) => id
                .len()
                .checked_add(text.len())
                .ok_or_else(|| input_error("record", "retained payload length overflow")),
            Self::Native { encoded_bytes, .. } => Ok(*encoded_bytes),
        }
    }
}

struct EncodedSize {
    bytes: usize,
    limit: usize,
}

impl io::Write for EncodedSize {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.bytes = self
            .bytes
            .checked_add(bytes.len())
            .filter(|&total| total <= self.limit)
            .ok_or_else(|| io::Error::other("native append payload limit"))?;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl AppendInput {
    const fn new(limits: InputLimits) -> Self {
        Self {
            limits,
            line: Vec::new(),
            line_number: 1,
            wire_bytes: 0,
            retained_bytes: 0,
            documents: BTreeMap::new(),
            format: AppendFormat::Text,
            reject_duplicate_ids: false,
        }
    }

    #[cfg(test)]
    fn new_native(limits: InputLimits) -> Self {
        Self {
            format: AppendFormat::Native,
            ..Self::new(limits)
        }
    }

    fn push(&mut self, cx: &Cx, bytes: &[u8]) -> SearchResult<()> {
        retained_search_checkpoint(cx)?;
        self.wire_bytes = self
            .wire_bytes
            .checked_add(bytes.len())
            .filter(|&total| total <= self.limits.wire_bytes)
            .ok_or_else(|| limit_error("stream", "encoded-byte", self.limits.wire_bytes))?;
        for part in bytes.split_inclusive(|&byte| byte == b'\n') {
            retained_search_checkpoint(cx)?;
            let complete = part.last() == Some(&b'\n');
            let content = if complete {
                &part[..part.len() - 1]
            } else {
                part
            };
            let required = self
                .line
                .len()
                .checked_add(content.len())
                .filter(|&total| total <= self.limits.record_bytes)
                .ok_or_else(|| {
                    limit_error(
                        format!("line {}", self.line_number),
                        "record-byte",
                        self.limits.record_bytes,
                    )
                })?;
            if required > self.line.capacity() {
                // Geometric growth with a capped reservation request: an
                // unterminated record cannot request unbounded buffering.
                let capacity = required
                    .max(self.line.capacity().saturating_mul(2).max(READ_CHUNK_BYTES))
                    .min(self.limits.record_bytes);
                self.line
                    .try_reserve_exact(capacity - self.line.len())
                    .map_err(|_| input_error("record", "cannot reserve append record buffer"))?;
            }
            self.line.extend_from_slice(content);
            if complete {
                self.accept_line(cx)?;
                self.line.clear();
                self.line_number = self
                    .line_number
                    .checked_add(1)
                    .ok_or_else(|| input_error("stream", "append line number overflow"))?;
            }
        }
        retained_search_checkpoint(cx)
    }

    fn accept_line(&mut self, cx: &Cx) -> SearchResult<()> {
        retained_search_checkpoint(cx)?;
        let location = || format!("line {}", self.line_number);
        let line = std::str::from_utf8(&self.line)
            .map_err(|_| input_error(location(), "append input must be valid UTF-8"))?;
        if line.trim().is_empty() {
            return Ok(());
        }
        let decode_error = |error: serde_json::Error| {
            // serde's Display can quote a private body or ID on a type error.
            // Position and category diagnose malformed input without echoing it.
            input_error(
                location(),
                format!(
                    "{} ({:?} at column {})",
                    match self.format {
                        AppendFormat::Mutations => "expected an upsert with complete source fields or a delete with only id",
                        AppendFormat::Native => "expected a strict native document with id and content (or text), optional title and string metadata",
                        AppendFormat::Text => "expected a JSON object with string id and text fields",
                    },
                    error.classify(),
                    error.column(),
                ),
            )
        };
        let (id, record) = match self.format {
            AppendFormat::Mutations => match serde_json::from_str(line).map_err(decode_error)? {
                NativeMutation::Upsert(value) => {
                    AppendRecord::native(value, self.line_number, self.limits.retained_bytes)?
                }
                NativeMutation::Delete { id } => (id, AppendRecord::Delete),
            },
            AppendFormat::Native => {
                let value = serde_json::from_str(line).map_err(decode_error)?;
                AppendRecord::native(value, self.line_number, self.limits.retained_bytes)?
            }
            AppendFormat::Text => {
                #[derive(Deserialize)]
                struct Document {
                    id: String,
                    text: String,
                }
                let document: Document = serde_json::from_str(line).map_err(decode_error)?;
                (document.id, AppendRecord::Text(document.text))
            }
        };
        retained_search_checkpoint(cx)?;
        if !valid_document_id(&id) {
            return Err(input_error(
                location(),
                "document IDs must be nonblank, contain no reserved NUL byte, and fit the vector record's 65535-byte limit",
            ));
        }
        let previous = self.documents.get(&id);
        if previous.is_some() && self.reject_duplicate_ids {
            return Err(input_error(
                location(),
                "duplicate document IDs are not allowed in a complete native source inventory; the batch was not applied",
            ));
        }
        if previous.is_none() && self.documents.len() >= self.limits.documents {
            return Err(limit_error(
                location(),
                "distinct-document",
                self.limits.documents,
            ));
        }
        // Replacement releases the superseded body, rather than charging its
        // size forever. Encoded-byte accounting still bounds repeated updates.
        let old_bytes = previous.map_or(Ok(0), |previous| previous.retained_bytes(&id))?;
        let new_bytes = record.retained_bytes(&id)?;
        let retained_bytes = self
            .retained_bytes
            .checked_sub(old_bytes)
            .and_then(|total| total.checked_add(new_bytes))
            .filter(|&total| total <= self.limits.retained_bytes)
            .ok_or_else(|| {
                limit_error(
                    location(),
                    "retained-payload-byte",
                    self.limits.retained_bytes,
                )
            })?;
        self.documents.insert(id, record);
        self.retained_bytes = retained_bytes;
        Ok(())
    }

    fn finish(mut self, cx: &Cx) -> SearchResult<BTreeMap<String, AppendDocument>> {
        retained_search_checkpoint(cx)?;
        if !self.line.is_empty() {
            self.accept_line(cx)?;
        }
        // Release the (possibly large) encoded record before canonicalizing.
        drop(self.line);
        let canonicalizer = DefaultCanonicalizer::default();
        let mut documents = BTreeMap::new();
        for (id, record) in self.documents {
            let AppendRecord::Text(text) = record else {
                return Err(input_error(
                    "preparation",
                    "native input requires native preparation",
                ));
            };
            retained_search_checkpoint(cx)?;
            let embedding_text = canonicalizer.canonicalize(&text);
            retained_search_checkpoint(cx)?;
            let lexical_text = LEXICAL_CANONICALIZER.canonicalize(&text);
            retained_search_checkpoint(cx)?;
            if embedding_text.trim().is_empty() || lexical_text.trim().is_empty() {
                return Err(input_error(
                    "empty_canonical_text",
                    "every final document body must contain canonical text; the batch was not applied",
                ));
            }
            if embedding_text.len() > self.limits.record_bytes
                || lexical_text.len() > self.limits.record_bytes
            {
                return Err(limit_error(
                    "canonical_document",
                    "record-byte",
                    self.limits.record_bytes,
                ));
            }
            self.retained_bytes = self
                .retained_bytes
                .checked_sub(text.len())
                .and_then(|total| total.checked_add(embedding_text.len()))
                .and_then(|total| total.checked_add(lexical_text.len()))
                .filter(|&total| total <= self.limits.retained_bytes)
                .ok_or_else(|| {
                    limit_error(
                        "canonical_batch",
                        "retained-payload-byte",
                        self.limits.retained_bytes,
                    )
                })?;
            documents.insert(
                id,
                AppendDocument {
                    embedding_text,
                    lexical_text,
                },
            );
        }
        retained_search_checkpoint(cx)?;
        Ok(documents)
    }

    fn finish_native(
        mut self,
        cx: &Cx,
    ) -> SearchResult<BTreeMap<String, Option<IndexableDocument>>> {
        retained_search_checkpoint(cx)?;
        if !self.line.is_empty() {
            self.accept_line(cx)?;
        }
        drop(self.line);
        let mut documents = BTreeMap::new();
        for (id, record) in self.documents {
            retained_search_checkpoint(cx)?;
            let document = match record {
                AppendRecord::Native { document, .. } => Some(document),
                AppendRecord::Delete => None,
                AppendRecord::Text(_) => return Err(input_error(
                    "preparation", "native preparation requires native input",
                )),
            };
            documents.insert(id, document);
        }
        retained_search_checkpoint(cx)?;
        Ok(documents)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use asupersync::io::ReadBuf;
    use asupersync::test_utils::run_test_with_cx;
    use std::pin::Pin;
    use std::task::{Context, Poll};

    // Keep the canonical-input transport cases below on the same preparation
    // they have always exercised; native cases select their own finalizer.
    fn read_sync<R: Read>(
        cx: &Cx,
        reader: &mut R,
        limits: InputLimits,
    ) -> SearchResult<BTreeMap<String, AppendDocument>> {
        super::read_sync(cx, reader, AppendInput::new(limits), AppendInput::finish)
    }

    async fn read_async<R: AsyncRead + Unpin>(
        cx: &Cx,
        reader: &mut R,
        limits: InputLimits,
    ) -> SearchResult<BTreeMap<String, AppendDocument>> {
        super::read_async(cx, reader, AppendInput::new(limits), AppendInput::finish).await
    }

    #[cfg(target_os = "linux")]
    async fn read_nonblocking(
        cx: &Cx,
        reader: &mut std::fs::File,
        limits: InputLimits,
    ) -> SearchResult<BTreeMap<String, AppendDocument>> {
        super::read_nonblocking(cx, reader, AppendInput::new(limits), AppendInput::finish).await
    }

    fn record(id: &str, text: &str) -> Vec<u8> {
        let mut bytes = serde_json::to_vec(&serde_json::json!({"id": id, "text": text})).unwrap();
        bytes.push(b'\n');
        bytes
    }

    fn parse(
        cx: &Cx,
        bytes: &[u8],
        chunk: usize,
        limits: InputLimits,
    ) -> SearchResult<BTreeMap<String, AppendDocument>> {
        let mut parser = AppendInput::new(limits);
        for part in bytes.chunks(chunk) {
            parser.push(cx, part)?;
        }
        parser.finish(cx)
    }

    fn parse_native(
        cx: &Cx,
        bytes: &[u8],
        chunk: usize,
        limits: InputLimits,
    ) -> SearchResult<BTreeMap<String, IndexableDocument>> {
        let mut parser = AppendInput::new_native(limits);
        for part in bytes.chunks(chunk) {
            parser.push(cx, part)?;
        }
        expect_upserts(parser, cx)
    }

    fn expect_upserts(
        parser: AppendInput,
        cx: &Cx,
    ) -> SearchResult<BTreeMap<String, IndexableDocument>> {
        Ok(parser
            .finish_native(cx)?
            .into_iter()
            .map(|(id, edit)| (id, edit.expect("document input must produce an upsert")))
            .collect())
    }

    fn native_record(document: &IndexableDocument) -> Vec<u8> {
        let mut bytes = serde_json::to_vec(document).unwrap();
        bytes.push(b'\n');
        bytes
    }

    #[test]
    fn native_mutations_charge_final_edits_and_validate_superseded_records() {
        run_test_with_cx(|cx| async move {
            let make_input = || AppendInput {
                format: AppendFormat::Mutations,
                ..AppendInput::new(INPUT_LIMITS)
            };
            let mut input = make_input();
            let upsert =
                br#"{"op":"upsert","id":"a","text":"source","title":"A","metadata":{"tag":"x"}}"#;
            input.push(&cx, upsert).unwrap();
            input.push(&cx, b"\n").unwrap();
            let upsert_bytes = input.retained_bytes;
            input
                .push(&cx, b"{\"op\":\"delete\",\"id\":\"a\"}\n")
                .unwrap();
            assert_eq!(input.retained_bytes, 1);
            for byte in upsert {
                input.push(&cx, std::slice::from_ref(byte)).unwrap();
            }
            input.push(&cx, b"\r\n").unwrap();
            assert_eq!(input.retained_bytes, upsert_bytes);
            input.push(&cx, br#"{"id":"old","op":"delete"}"#).unwrap();
            let edits = input.finish_native(&cx).unwrap();
            assert_eq!(edits.len(), 2);
            let kept = edits["a"].as_ref().unwrap();
            assert_eq!(kept.title.as_deref(), Some("A"));
            assert_eq!(kept.metadata["tag"], "x");
            assert!(edits["old"].is_none());

            for malformed in [
                r#"{"op":"delete","id":"private","content":"body"}"#,
                r#"{"op":"delete","id":"private","id":"again"}"#,
                r#"{"op":"delete","op":"upsert","id":"private"}"#,
                r#"{"op":"upsert","id":"private","text":"alias","content":"duplicate"}"#,
                r#"{"op":"delete","id":"\u0000private"}"#,
                r#"{"id":"private","content":"missing tag"}"#,
            ] {
                let bytes = format!(
                    "{{\"op\":\"delete\",\"id\":\"good\"}}\n{malformed}\n{{\"op\":\"delete\",\"id\":\"private\"}}"
                );
                let error = make_input().push(&cx, bytes.as_bytes()).unwrap_err();
                assert!(error.to_string().contains("line 2"));
                assert!(!error.to_string().contains("private"));
            }
        });
    }

    fn parse_native_inventory(
        cx: &Cx,
        bytes: &[u8],
        chunk: usize,
        limits: InputLimits,
    ) -> SearchResult<BTreeMap<String, IndexableDocument>> {
        let mut parser = AppendInput {
            reject_duplicate_ids: true,
            ..AppendInput::new_native(limits)
        };
        for part in bytes.chunks(chunk) {
            parser.push(cx, part)?;
        }
        expect_upserts(parser, cx)
    }

    #[test]
    fn native_inventory_rejects_duplicate_ids_before_later_replacements() {
        run_test_with_cx(|cx| async move {
            for repeated_content in ["private-original", "private-changed"] {
                let mut bytes = record("private-id", "private-original");
                bytes.extend(record("private-id", repeated_content));
                bytes.extend(record("other", "valid"));
                bytes.extend(record("private-id", "private-final"));
                bytes.pop();
                for chunk in [1, 3, 7, bytes.len()] {
                    let error =
                        parse_native_inventory(&cx, &bytes, chunk, INPUT_LIMITS).unwrap_err();
                    let display = error.to_string();
                    assert!(matches!(
                        error,
                        SearchError::InvalidConfig { field, value, reason }
                            if field == "append_batch.input"
                                && value == "line 2"
                                && reason.contains("duplicate document IDs")
                    ));
                    for private in [
                        "private-id",
                        "private-original",
                        "private-changed",
                        "private-final",
                    ] {
                        assert!(!display.contains(private), "{display}");
                    }
                    let appended = parse_native(&cx, &bytes, chunk, INPUT_LIMITS).unwrap();
                    assert_eq!(appended.len(), 2);
                    assert_eq!(appended["private-id"].content, "private-final");
                }
            }
            // Schema validation precedes duplicate-ID classification, and no
            // later valid replacement can hide a malformed inventory record.
            let mut invalid = record("same", "accepted");
            invalid.extend_from_slice(b"{\"id\":\"same\",\"content\":false}\n");
            invalid.extend(record("same", "would otherwise replace"));
            let error = parse_native_inventory(&cx, &invalid, 1, INPUT_LIMITS).unwrap_err();
            assert!(matches!(
                error,
                SearchError::InvalidConfig { value, reason, .. }
                    if value == "line 2" && reason.contains("strict native document")
            ));
        });
    }

    #[test]
    fn native_inventory_keeps_empty_input_valid_and_retains_admission_limits() {
        run_test_with_cx(|cx| async move {
            for empty in [b"".as_slice(), b" \t\r\n\n"] {
                assert!(
                    parse_native_inventory(&cx, empty, 1, INPUT_LIMITS)
                        .unwrap()
                        .is_empty()
                );
            }
            let document = IndexableDocument::new("complete", "")
                .with_title(" Title\r\nCafe\u{301} ")
                .with_metadata("private", "unchanged");
            let bytes = native_record(&document);
            let parsed = parse_native_inventory(&cx, &bytes, 1, INPUT_LIMITS).unwrap();
            assert_eq!(
                serde_json::to_value(&parsed["complete"]).unwrap(),
                serde_json::to_value(&document).unwrap(),
            );
            assert_limit(
                parse_native_inventory(
                    &cx,
                    &bytes,
                    1,
                    InputLimits {
                        retained_bytes: serde_json::to_vec(&document).unwrap().len() - 1,
                        ..INPUT_LIMITS
                    },
                )
                .unwrap_err(),
                "retained-payload-byte",
            );
            let mut invalid_tail = bytes;
            invalid_tail.extend_from_slice(b"{\"id\":\"incomplete\"");
            assert!(parse_native_inventory(&cx, &invalid_tail, 1, INPUT_LIMITS).is_err());
        });
    }

    #[test]
    fn native_file_input_selects_unique_inventory_policy_without_changing_append() {
        run_test_with_cx(|cx| async move {
            let parent = tempfile::tempdir().unwrap();
            let path = parent.path().join("source.jsonl");
            let root = parent.path().join("must-not-create");
            let mut bytes = record("same", "first");
            bytes.extend(record("same", "last"));
            std::fs::write(&path, &bytes).unwrap();
            let mut runtime =
                FsfsRuntime::new(crate::FsfsConfig::default()).with_cli_input(crate::CliInput {
                    command: crate::CliCommand::AppendBatch,
                    input_file: Some(path.clone()),
                    index_dir: Some(root.clone()),
                    ..crate::CliInput::default()
                });
            let appended = read_native_append_edits(&cx, &runtime).await.unwrap();
            assert_eq!(appended["same"].as_ref().unwrap().content, "last");
            runtime.cli_input.authority_replace_source = true;
            let error = read_native_append_edits(&cx, &runtime)
                .await
                .unwrap_err();
            assert!(matches!(
                error,
                SearchError::InvalidConfig { reason, .. }
                    if reason.contains("duplicate document IDs")
            ));
            // Native-only inventory selection cannot alter legacy append's
            // canonicalization or its established duplicate replacement policy.
            let legacy = read_append_documents(&cx, &runtime).await.unwrap();
            assert_eq!(legacy["same"].embedding_text, "last");
            assert_eq!(std::fs::read(&path).unwrap(), bytes);
            assert!(!root.exists());
            std::fs::write(&path, b"").unwrap();
            assert!(
                read_native_append_edits(&cx, &runtime)
                    .await
                    .unwrap()
                    .is_empty()
            );
            assert!(!root.exists());
        });
    }

    #[test]
    fn native_prepared_source_retains_unicode_full_text_titles_metadata_and_empty_content() {
        run_test_with_cx(|cx| async move {
            let content = format!(
                "# Cafe\u{301}\r\n```rust\r\n{}tail-sentinel 🦀\r\n```\r\n",
                "  let retained = \"東京\";\r\n".repeat(700),
            );
            let original = IndexableDocument::new("opaque/東京", content)
                .with_title(" Title\r\nCafe\u{301} ")
                .with_metadata("private-path", "literal/../source\0value")
                .with_metadata("version", "complete");
            let bytes = native_record(&original);
            for chunk in [1, 2, 3, 7, 64 * 1024] {
                let actual = parse_native(&cx, &bytes, chunk, INPUT_LIMITS).unwrap();
                assert_eq!(
                    serde_json::to_value(&actual[&original.id]).unwrap(),
                    serde_json::to_value(&original).unwrap(),
                );
                assert!(actual[&original.id].content.contains("tail-sentinel"));
                assert!(actual[&original.id].content.chars().count() > 2_000);
            }
            for content in ["", " \r\n\t"] {
                let original =
                    IndexableDocument::new("zero-signal", content).with_title("retained title");
                let actual = parse_native(&cx, &native_record(&original), 1, INPUT_LIMITS).unwrap();
                assert_eq!(actual["zero-signal"].content, content);
                assert_eq!(actual["zero-signal"].title, original.title);
            }
            assert!(
                parse_native(&cx, b"\r\n\t ", 1, INPUT_LIMITS)
                    .unwrap()
                    .is_empty()
            );
        });
    }

    #[test]
    fn native_alias_and_last_record_replace_all_source_fields_without_merging() {
        run_test_with_cx(|cx| async move {
            let original = IndexableDocument::new("same", "obsolete")
                .with_title("obsolete title")
                .with_metadata("obsolete", "metadata");
            let mut bytes = native_record(&original);
            bytes.extend(record("same", "café 🦀\r\n  exact body"));
            bytes.pop();
            let parsed = parse_native(&cx, &bytes, 1, INPUT_LIMITS).unwrap();
            assert_eq!(parsed.len(), 1);
            assert_eq!(parsed["same"].content, "café 🦀\r\n  exact body");
            assert!(parsed["same"].title.is_none());
            assert!(parsed["same"].metadata.is_empty());
        });
    }

    #[test]
    fn native_invalid_tail_aliases_and_overwritten_records_are_rejected_without_echoing_source() {
        run_test_with_cx(|cx| async move {
            let valid = record("accepted", "before invalid input");
            for invalid in [
                br#"{"id":"private-id","content":"private-body","text":"duplicate"}"#.as_slice(),
                br#"{"id":"private-id","content":"private-body","unknown":"private-value"}"#,
                br#"{"id":"private-id","content":"private-body","metadata":{"key":7}}"#,
                br#"{"id":"private-id","content":"private-body","title":[]}"#,
                br#"{"id":"private-id","content":false}"#,
                br#"{"id":"private-id","content":"private-body""#,
                br#"{"id":" ","content":"private-body"}"#,
                br#"{"id":"private\u0000id","content":"private-body"}"#,
                b"\xff",
            ] {
                let mut bytes = valid.clone();
                bytes.extend_from_slice(invalid);
                let error = parse_native(&cx, &bytes, 1, INPUT_LIMITS).unwrap_err();
                let display = error.to_string();
                for private in ["private-id", "private-body", "private-value"] {
                    assert!(!display.contains(private), "{display}");
                }
                // Even a later replacement for the invalid ID cannot hide it.
                bytes.push(b'\n');
                bytes.extend(record("private-id", "replacement"));
                assert!(parse_native(&cx, &bytes, 5, INPUT_LIMITS).is_err());
            }
            let id = "x".repeat(usize::from(u16::MAX) + 1);
            assert!(parse_native(&cx, &record(&id, "body"), 1_024, INPUT_LIMITS).is_err());
        });
    }

    #[test]
    fn native_limits_charge_complete_serialized_fields_and_release_replaced_documents() {
        run_test_with_cx(|cx| async move {
            let document = IndexableDocument::new("東京", "body\n\0")
                .with_title("a title larger than the body")
                .with_metadata("escaped", "\"\\\r\n\0")
                .with_metadata("large", "metadata ".repeat(80));
            let bytes = native_record(&document);
            let encoded = serde_json::to_vec(&document).unwrap().len();
            let limits = InputLimits {
                wire_bytes: bytes.len(),
                record_bytes: bytes.len() - 1,
                retained_bytes: encoded,
                documents: 1,
            };
            assert!(parse_native(&cx, &bytes, 3, limits).is_ok());
            for (limit, name) in [
                (
                    InputLimits {
                        wire_bytes: bytes.len() - 1,
                        ..limits
                    },
                    "encoded-byte",
                ),
                (
                    InputLimits {
                        record_bytes: bytes.len() - 2,
                        ..limits
                    },
                    "record-byte",
                ),
                (
                    InputLimits {
                        retained_bytes: encoded - 1,
                        ..limits
                    },
                    "retained-payload-byte",
                ),
            ] {
                assert_limit(parse_native(&cx, &bytes, 2, limit).unwrap_err(), name);
            }
            let mut parser = AppendInput::new_native(InputLimits {
                wire_bytes: INPUT_LIMITS.wire_bytes,
                ..limits
            });
            let replacement = IndexableDocument::new("東京", "");
            let replacement_size = serde_json::to_vec(&replacement).unwrap().len();
            for _ in 0..100 {
                parser.push(&cx, &bytes).unwrap();
                assert_eq!(parser.retained_bytes, encoded);
                parser.push(&cx, &native_record(&replacement)).unwrap();
                assert_eq!(parser.retained_bytes, replacement_size);
                assert_eq!(parser.documents.len(), 1);
            }
            let retained = expect_upserts(parser, &cx).unwrap();
            assert_eq!(retained["東京"].content, "");
            assert!(retained["東京"].metadata.is_empty());
            let mut distinct = AppendInput::new_native(InputLimits {
                documents: 1,
                ..INPUT_LIMITS
            });
            distinct.push(&cx, &native_record(&replacement)).unwrap();
            assert_limit(
                distinct.push(&cx, &record("other", "body")).unwrap_err(),
                "distinct-document",
            );
        });
    }

    #[test]
    fn native_sync_and_async_transports_keep_full_source_and_preserve_cancellation() {
        run_test_with_cx(|cx| async move {
            let document = IndexableDocument::new("native", "prepared 🦀\r\n".repeat(20_000))
                .with_metadata("source", "complete");
            let bytes = native_record(&document);
            let sync = super::read_sync(
                &cx,
                &mut bytes.as_slice(),
                AppendInput::new_native(INPUT_LIMITS),
                AppendInput::finish_native,
            )
            .unwrap();
            let asynchronous = super::read_async(
                &cx,
                &mut bytes.as_slice(),
                AppendInput::new_native(INPUT_LIMITS),
                AppendInput::finish_native,
            )
            .await
            .unwrap();
            assert_eq!(
                serde_json::to_value(&sync["native"]).unwrap(),
                serde_json::to_value(&document).unwrap(),
            );
            assert_eq!(
                serde_json::to_value(&asynchronous).unwrap(),
                serde_json::to_value(&sync).unwrap(),
            );
            for eof in [false, true] {
                let mut reader = CancelReader {
                    cx: &cx,
                    eof,
                    reads: 0,
                };
                let result = super::read_sync(
                    &cx,
                    &mut reader,
                    AppendInput::new_native(INPUT_LIMITS),
                    AppendInput::finish_native,
                );
                cx.set_cancel_requested(false);
                assert!(matches!(result, Err(SearchError::Cancelled { .. })));
                assert_eq!(reader.reads, 1);
                let result = super::read_async(
                    &cx,
                    &mut reader,
                    AppendInput::new_native(INPUT_LIMITS),
                    AppendInput::finish_native,
                )
                .await;
                cx.set_cancel_requested(false);
                assert!(matches!(result, Err(SearchError::Cancelled { .. })));
                assert_eq!(reader.reads, 2);
            }
        });
    }

    #[test]
    fn native_file_input_admits_complete_documents_before_creating_any_store() {
        run_test_with_cx(|cx| async move {
            let parent = tempfile::tempdir().unwrap();
            let path = parent.path().join("native.jsonl");
            let root = parent.path().join("must-not-create");
            let document = IndexableDocument::new("opaque-id", " exact prepared source\r\n")
                .with_title("retained title")
                .with_metadata("version", "original");
            let bytes = native_record(&document);
            std::fs::write(&path, &bytes).unwrap();
            let runtime =
                FsfsRuntime::new(crate::FsfsConfig::default()).with_cli_input(crate::CliInput {
                    command: crate::CliCommand::AppendBatch,
                    input_file: Some(path.clone()),
                    index_dir: Some(root.clone()),
                    ..crate::CliInput::default()
                });
            let accepted = read_native_append_edits(&cx, &runtime).await.unwrap();
            assert_eq!(
                serde_json::to_value(&accepted["opaque-id"]).unwrap(),
                serde_json::to_value(&document).unwrap(),
            );
            assert_eq!(std::fs::read(&path).unwrap(), bytes);
            assert!(!root.exists());
            let mut invalid_tail = bytes;
            invalid_tail.extend_from_slice(br#"{"id":"private-id","text":false}"#);
            std::fs::write(&path, &invalid_tail).unwrap();
            assert!(read_native_append_edits(&cx, &runtime).await.is_err());
            assert_eq!(std::fs::read(&path).unwrap(), invalid_tail);
            assert!(!root.exists());
        });
    }

    fn assert_limit(error: SearchError, name: &str) {
        assert!(
            matches!(error, SearchError::InvalidConfig { field, reason, .. }
                if field == "append_batch.input" && reason.contains(name))
        );
    }

    #[test]
    fn all_chunk_boundaries_preserve_unicode_crlf_and_last_write_wins() {
        run_test_with_cx(|cx| async move {
            let mut bytes = "\u{2003}\r\n".as_bytes().to_vec();
            bytes.extend(record("東京", "obsolete"));
            bytes.extend(record("alpha", "hello"));
            bytes.extend(record("東京", "café 🦀"));
            // Final record deliberately has no trailing newline.
            bytes.pop();
            let expected = BTreeMap::from([
                (
                    "alpha".to_owned(),
                    AppendDocument {
                        embedding_text: "hello".to_owned(),
                        lexical_text: "hello".to_owned(),
                    },
                ),
                (
                    "東京".to_owned(),
                    AppendDocument {
                        embedding_text: "café 🦀".to_owned(),
                        lexical_text: "café 🦀".to_owned(),
                    },
                ),
            ]);
            for chunk in 1..=bytes.len() {
                assert_eq!(parse(&cx, &bytes, chunk, INPUT_LIMITS).unwrap(), expected);
            }
            let crlf = b"{\"id\":\"x\",\"text\":\"hello\"}\r\n";
            assert_eq!(
                parse(&cx, crlf, 1, INPUT_LIMITS).unwrap()["x"].embedding_text,
                "hello"
            );
        });
    }

    #[test]
    fn record_and_wire_limits_include_exact_boundaries() {
        run_test_with_cx(|cx| async move {
            let bytes = record("x", "hello");
            let exact = InputLimits {
                wire_bytes: bytes.len(),
                record_bytes: bytes.len() - 1,
                ..INPUT_LIMITS
            };
            assert_eq!(
                parse(&cx, &bytes, 1, exact).unwrap()["x"].embedding_text,
                "hello"
            );
            assert_limit(
                parse(
                    &cx,
                    &bytes,
                    1,
                    InputLimits {
                        wire_bytes: bytes.len() - 1,
                        ..exact
                    },
                )
                .unwrap_err(),
                "encoded-byte",
            );
            assert_limit(
                parse(
                    &cx,
                    &bytes,
                    1,
                    InputLimits {
                        record_bytes: bytes.len() - 2,
                        ..exact
                    },
                )
                .unwrap_err(),
                "record-byte",
            );
            let mut blanks = bytes;
            blanks.extend_from_slice(b"\n\n");
            assert_limit(parse(&cx, &blanks, 1, exact).unwrap_err(), "encoded-byte");
        });
    }

    #[test]
    fn unterminated_record_is_bounded_before_growth() {
        run_test_with_cx(|cx| async move {
            let limits = InputLimits {
                record_bytes: 128,
                ..INPUT_LIMITS
            };
            let mut input = AppendInput::new(limits);
            input.push(&cx, &[b' '; 128]).unwrap();
            let capacity = input.line.capacity();
            assert_limit(input.push(&cx, b"x").unwrap_err(), "record-byte");
            assert_eq!(input.line.len(), 128);
            assert_eq!(input.line.capacity(), capacity);
        });
    }

    #[test]
    fn duplicate_updates_release_old_payload_and_do_not_consume_new_id_slots() {
        run_test_with_cx(|cx| async move {
            let limits = InputLimits {
                retained_bytes: 10,
                documents: 1,
                ..INPUT_LIMITS
            };
            let mut parser = AppendInput::new(limits);
            for _ in 0..1_000 {
                parser.push(&cx, &record("x", "123456789")).unwrap();
                assert_eq!(parser.retained_bytes, 10);
                parser.push(&cx, &record("x", "a")).unwrap();
                assert_eq!(parser.retained_bytes, 2);
                assert_eq!(parser.documents.len(), 1);
            }
            assert_eq!(parser.finish(&cx).unwrap()["x"].embedding_text, "a");
            let mut parser = AppendInput::new(limits);
            parser.push(&cx, &record("x", "a")).unwrap();
            assert_limit(
                parser.push(&cx, &record("y", "b")).unwrap_err(),
                "distinct-document",
            );
        });
    }

    #[test]
    fn retained_payload_counts_id_and_decoded_body_bytes() {
        run_test_with_cx(|cx| async move {
            let bytes = record("ab", "é");
            let limits = InputLimits {
                retained_bytes: 6,
                ..INPUT_LIMITS
            };
            assert!(parse(&cx, &bytes, 2, limits).is_ok());
            // The final payload holds the ID and both canonical text bodies,
            // even when the two bodies happen to be equal.
            assert_limit(
                parse(
                    &cx,
                    &bytes,
                    2,
                    InputLimits {
                        retained_bytes: 5,
                        ..limits
                    },
                )
                .unwrap_err(),
                "retained-payload-byte",
            );
            assert_limit(
                parse(
                    &cx,
                    &bytes,
                    2,
                    InputLimits {
                        retained_bytes: 3,
                        ..limits
                    },
                )
                .unwrap_err(),
                "retained-payload-byte",
            );
            let mut parser = AppendInput::new(InputLimits {
                retained_bytes: 4,
                ..limits
            });
            parser.push(&cx, &record("x", "a")).unwrap();
            assert_limit(
                parser.push(&cx, &record("y", "abc")).unwrap_err(),
                "retained-payload-byte",
            );
        });
    }

    #[test]
    fn canonicalization_only_applies_to_final_bodies() {
        run_test_with_cx(|cx| async move {
            let mut bytes = record("x", "");
            bytes.extend(record("x", "hello"));
            assert_eq!(
                parse(&cx, &bytes, 3, INPUT_LIMITS).unwrap()["x"].embedding_text,
                "hello"
            );
            bytes.extend(record("x", "  "));
            assert!(matches!(parse(&cx, &bytes, 3, INPUT_LIMITS),
                    Err(SearchError::InvalidConfig { value, .. }) if value == "empty_canonical_text"));
        });
    }

    #[test]
    fn final_bodies_keep_lexical_suffixes_and_code_while_bounding_embedding_input() {
        run_test_with_cx(|cx| async move {
            let long = format!(
                "# Café\r\n{}\r\nlexicaltailsentinel",
                "context ".repeat(400)
            );
            let code = format!(
                "```rust\r\n{}lexicalmiddlesentinel\r\n{}```\r\n",
                "let before = 1;\r\n".repeat(25),
                "let after = 2;\r\n".repeat(25),
            );
            for (text, marker) in [
                (long, "lexicaltailsentinel"),
                (code, "lexicalmiddlesentinel"),
            ] {
                let mut bytes = record("x", "superseded body");
                bytes.extend(record("x", &text));
                let parsed = parse(&cx, &bytes, 7, INPUT_LIMITS).unwrap();
                let document = &parsed["x"];
                assert!(document.lexical_text.contains(marker));
                assert!(!document.embedding_text.contains(marker));
                assert!(document.embedding_text.chars().count() <= 2_000);
                assert_eq!(
                    document.embedding_text,
                    DefaultCanonicalizer::default().canonicalize(&text),
                    "embeddings must canonicalize the original body, before lexical normalization removes code fences",
                );
                assert_eq!(
                    document.lexical_text,
                    LEXICAL_CANONICALIZER.canonicalize(&text),
                );
            }
        });
    }

    #[test]
    fn invalid_input_is_not_silently_skipped_or_echoed_in_diagnostics() {
        run_test_with_cx(|cx| async move {
            let mut bytes = record("good", "hello");
            bytes.extend_from_slice(b"{\"id\":\"private-id\",\"text\":[\"private-body\"]}\n");
            let error = parse(&cx, &bytes, 4, INPUT_LIMITS).unwrap_err();
            let display = error.to_string();
            assert!(!display.contains("private-id"));
            assert!(!display.contains("private-body"));
            assert!(matches!(error, SearchError::InvalidConfig { value, .. } if value == "line 2"));
            for invalid in [
                b"\xff\n".as_slice(),
                b"{\"id\":\"\",\"text\":\"hello\"}\n",
                b"[]\n",
            ] {
                assert!(parse(&cx, invalid, 1, INPUT_LIMITS).is_err());
            }
            let id = "x".repeat(usize::from(u16::MAX) + 1);
            assert!(parse(&cx, &record(&id, "hello"), 1024, INPUT_LIMITS).is_err());
            for id in ["private\0source", "alpha.md\0fsfs-window-v1:1"] {
                let error = parse(&cx, &record(id, "hello"), 1, INPUT_LIMITS).unwrap_err();
                assert!(
                    matches!(error, SearchError::InvalidConfig { ref field, .. } if field == "append_batch.input")
                );
                assert!(!error.to_string().contains("private"));
            }
        });
    }

    #[test]
    fn empty_input_and_only_blank_lines_are_empty_batches() {
        run_test_with_cx(|cx| async move {
            for bytes in [b"".as_slice(), b"\n\r\n\t  "] {
                assert!(parse(&cx, bytes, 1, INPUT_LIMITS).unwrap().is_empty());
            }
        });
    }

    #[test]
    fn wire_accounting_overflow_fails_closed() {
        run_test_with_cx(|cx| async move {
            let mut input = AppendInput::new(InputLimits {
                wire_bytes: usize::MAX,
                ..INPUT_LIMITS
            });
            input.wire_bytes = usize::MAX;
            assert_limit(input.push(&cx, b"x").unwrap_err(), "encoded-byte");
            assert!(input.line.is_empty());
            assert!(input.documents.is_empty());
        });
    }

    struct CancelReader<'a> {
        cx: &'a Cx,
        eof: bool,
        reads: usize,
    }

    impl Read for CancelReader<'_> {
        fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
            self.reads += 1;
            self.cx.set_cancel_requested(true);
            if self.eof {
                return Ok(0);
            }
            let bytes = record("x", "hello");
            buffer[..bytes.len()].copy_from_slice(&bytes);
            Ok(bytes.len())
        }
    }

    impl AsyncRead for CancelReader<'_> {
        fn poll_read(
            mut self: Pin<&mut Self>,
            _: &mut Context<'_>,
            buffer: &mut ReadBuf<'_>,
        ) -> Poll<io::Result<()>> {
            self.reads += 1;
            self.cx.set_cancel_requested(true);
            if !self.eof {
                buffer.put_slice(&record("x", "hello"));
            }
            Poll::Ready(Ok(()))
        }
    }

    #[test]
    fn sync_cancellation_is_observed_before_reads_after_data_and_at_eof() {
        run_test_with_cx(|cx| async move {
            let mut reader = CancelReader {
                cx: &cx,
                eof: false,
                reads: 0,
            };
            cx.set_cancel_requested(true);
            let result = read_sync(&cx, &mut reader, INPUT_LIMITS);
            cx.set_cancel_requested(false);
            assert!(matches!(result, Err(SearchError::Cancelled { .. })));
            assert_eq!(reader.reads, 0);
            for eof in [false, true] {
                reader.eof = eof;
                let result = read_sync(&cx, &mut reader, INPUT_LIMITS);
                cx.set_cancel_requested(false);
                assert!(matches!(result, Err(SearchError::Cancelled { .. })));
            }
            assert_eq!(reader.reads, 2);
        });
    }

    #[test]
    fn async_cancellation_is_observed_before_reads_after_data_and_at_eof() {
        run_test_with_cx(|cx| async move {
            let mut reader = CancelReader {
                cx: &cx,
                eof: false,
                reads: 0,
            };
            cx.set_cancel_requested(true);
            let result = read_async(&cx, &mut reader, INPUT_LIMITS).await;
            cx.set_cancel_requested(false);
            assert!(matches!(result, Err(SearchError::Cancelled { .. })));
            assert_eq!(reader.reads, 0);
            for eof in [false, true] {
                reader.eof = eof;
                let result = read_async(&cx, &mut reader, INPUT_LIMITS).await;
                cx.set_cancel_requested(false);
                assert!(matches!(result, Err(SearchError::Cancelled { .. })));
            }
            assert_eq!(reader.reads, 2);
        });
    }

    struct FailingReader {
        reads: usize,
    }

    impl Read for FailingReader {
        fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
            self.reads += 1;
            match self.reads {
                1 => Err(io::ErrorKind::Interrupted.into()),
                2 => {
                    let bytes = record("x", "hello");
                    buffer[..bytes.len()].copy_from_slice(&bytes);
                    Ok(bytes.len())
                }
                _ => Err(io::ErrorKind::PermissionDenied.into()),
            }
        }
    }

    #[test]
    fn io_failure_after_valid_records_returns_no_partial_batch() {
        run_test_with_cx(|cx| async move {
            let mut reader = FailingReader { reads: 0 };
            assert!(matches!(read_sync(&cx, &mut reader, INPUT_LIMITS),
                    Err(SearchError::Io(error)) if error.kind() == io::ErrorKind::PermissionDenied));
            assert_eq!(reader.reads, 3);
        });
    }

    #[test]
    fn async_and_sync_transports_match_the_streaming_state_machine() {
        run_test_with_cx(|cx| async move {
            let mut bytes = record("x", &"hello ".repeat(20_000));
            bytes.extend(record("x", "replacement"));
            bytes.extend(record("y", "other"));
            let expected = parse(&cx, &bytes, 7, INPUT_LIMITS).unwrap();
            assert_eq!(
                read_sync(&cx, &mut bytes.as_slice(), INPUT_LIMITS).unwrap(),
                expected,
            );
            assert_eq!(
                read_async(&cx, &mut bytes.as_slice(), INPUT_LIMITS)
                    .await
                    .unwrap(),
                expected,
            );
        });
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn nonblocking_pipe_preserves_final_bytes_limits_and_original_flags() {
        use rustix::fs::{OFlags, fcntl_getfl};
        use std::io::Write;

        run_test_with_cx(|cx| async move {
            let mut bytes = record("x", "superseded");
            bytes.extend(record("x", "café 🦀"));
            bytes.pop();
            for wire_bytes in [INPUT_LIMITS.wire_bytes, bytes.len() - 1] {
                let (source, mut writer) = io::pipe().unwrap();
                let inherited_flags = fcntl_getfl(&source).unwrap();
                assert!(!inherited_flags.contains(OFlags::NONBLOCK));
                let mut reader = open_nonblocking_pipe(&cx, &source).unwrap().unwrap();
                assert!(fcntl_getfl(&reader).unwrap().contains(OFlags::NONBLOCK));
                assert_eq!(fcntl_getfl(&source).unwrap(), inherited_flags);
                // Pause inside the final multibyte character. The record must
                // survive WouldBlock and finish when the producer closes.
                let split = bytes.len() - 3;
                writer.write_all(&bytes[..split]).unwrap();
                let mut pending = Box::pin(read_nonblocking(
                    &cx,
                    &mut reader,
                    InputLimits {
                        wire_bytes,
                        ..INPUT_LIMITS
                    },
                ));
                let first = std::future::poll_fn(|task| {
                    Poll::Ready(std::future::Future::poll(pending.as_mut(), task))
                })
                .await;
                assert!(first.is_pending());
                assert_eq!(fcntl_getfl(&source).unwrap(), inherited_flags);
                writer.write_all(&bytes[split..]).unwrap();
                drop(writer);
                let result = pending.await;
                if wire_bytes == INPUT_LIMITS.wire_bytes {
                    assert_eq!(result.unwrap()["x"].embedding_text, "café 🦀");
                } else {
                    assert_limit(result.unwrap_err(), "encoded-byte");
                }
                drop(reader);
                assert_eq!(fcntl_getfl(&source).unwrap(), inherited_flags);
            }
        });
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn regular_stdin_is_not_reopened_or_rewound() {
        use std::io::{Seek, Write};

        run_test_with_cx(|cx| async move {
            let mut file = tempfile::tempfile().unwrap();
            let prefix = record("already-consumed", "old body");
            file.write_all(&prefix).unwrap();
            file.write_all(&record("remaining", "new body")).unwrap();
            file.seek(io::SeekFrom::Start(u64::try_from(prefix.len()).unwrap()))
                .unwrap();
            assert!(open_nonblocking_pipe(&cx, &file).unwrap().is_none());
            let documents = read_sync(&cx, &mut file, INPUT_LIMITS).unwrap();
            assert_eq!(documents.len(), 1);
            assert_eq!(documents["remaining"].embedding_text, "new body");
            assert_eq!(
                file.stream_position().unwrap(),
                file.metadata().unwrap().len()
            );
        });
    }

    /// Exercise the real stdin branch in a subprocess, so no test mutates fd 0
    /// for its neighbors. The parent keeps a writer open and enforces a deadline:
    /// the old blocking reader cannot yield to request cancellation, and the old
    /// --file open cannot return on a FIFO with no writer. Neither failure may
    /// hang the test suite or leave a reader thread behind.
    #[cfg(target_os = "linux")]
    #[test]
    fn production_special_input_admission_is_bounded() {
        use rustix::fs::{Mode, fcntl_getfl, mkfifoat};
        use std::io::Write;
        use std::process::{Command, Stdio};
        use std::time::{Duration, Instant};

        const PROBE: &str = "FSFS_APPEND_SPECIAL_INPUT_PROBE";
        const TEST: &str = "runtime::retained_reuse::append_input::tests::production_special_input_admission_is_bounded";
        if let Ok(mode) = std::env::var(PROBE) {
            run_test_with_cx(|cx| async move {
                let parent = tempfile::tempdir().unwrap();
                let root = parent.path().join("store");
                let path = parent.path().join("input.fifo");
                let input_file = if mode == "fifo" {
                    mkfifoat(rustix::fs::CWD, &path, Mode::RUSR | Mode::WUSR).unwrap();
                    Some(path.clone())
                } else {
                    assert_eq!(mode, "pipe");
                    None
                };
                let runtime = FsfsRuntime::new(crate::FsfsConfig::default()).with_cli_input(
                    crate::CliInput {
                        command: crate::CliCommand::AppendBatch,
                        input_file,
                        index_dir: Some(root.clone()),
                        ..crate::CliInput::default()
                    },
                );
                let inherited_flags = fcntl_getfl(io::stdin()).unwrap();
                if mode == "pipe" {
                    let mut pending = Box::pin(read_append_documents(&cx, &runtime));
                    let first = std::future::poll_fn(|task| {
                        Poll::Ready(std::future::Future::poll(pending.as_mut(), task))
                    })
                    .await;
                    assert!(
                        first.is_pending(),
                        "held-open input must await its next chunk"
                    );
                    cx.set_cancel_requested(true);
                    let result = pending.await;
                    cx.set_cancel_requested(false);
                    assert!(matches!(result, Err(SearchError::Cancelled { .. })));
                } else {
                    assert!(matches!(
                        read_append_documents(&cx, &runtime).await,
                        Err(SearchError::InvalidConfig { field, reason, .. })
                            if field == "cli.append_batch.file" && reason.contains("regular file")
                    ));
                }
                assert_eq!(fcntl_getfl(io::stdin()).unwrap(), inherited_flags);
                assert!(
                    !root.exists(),
                    "admission must finish before store mutation"
                );
            });
            println!("append admission probe completed");
            return;
        }

        for mode in ["pipe", "fifo"] {
            let (reader, mut writer) = io::pipe().unwrap();
            let inherited_flags = fcntl_getfl(&reader).unwrap();
            writer
                .write_all(&record("accepted-before-cancel", "private body"))
                .unwrap();
            let mut child = Command::new(std::env::current_exe().unwrap())
                .args(["--exact", TEST, "--nocapture"])
                .env(PROBE, mode)
                .stdin(reader.try_clone().unwrap())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap();
            let deadline = Instant::now() + Duration::from_secs(5);
            let finished = loop {
                if child.try_wait().unwrap().is_some() {
                    break true;
                }
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    break false;
                }
                std::thread::sleep(Duration::from_millis(10));
            };
            let output = child.wait_with_output().unwrap();
            assert_eq!(fcntl_getfl(&reader).unwrap(), inherited_flags);
            // The writer stays open until after the child has returned.
            drop(writer);
            assert!(
                finished && output.status.success(),
                "{mode} admission did not finish independently of its writer: status={} stdout={} stderr={}",
                output.status,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr),
            );
            assert!(
                String::from_utf8_lossy(&output.stdout)
                    .contains("append admission probe completed")
            );
        }
    }

    #[test]
    fn production_file_path_admits_before_creating_any_store() {
        run_test_with_cx(|cx| async move {
            let parent = tempfile::tempdir().unwrap();
            let path = parent.path().join("input.jsonl");
            let root = parent.path().join("store");
            let bytes = record("not-a-source-path", "hello");
            std::fs::write(&path, &bytes).unwrap();
            let runtime =
                FsfsRuntime::new(crate::FsfsConfig::default()).with_cli_input(crate::CliInput {
                    command: crate::CliCommand::AppendBatch,
                    input_file: Some(path.clone()),
                    index_dir: Some(root.clone()),
                    ..crate::CliInput::default()
                });
            assert_eq!(
                read_append_documents(&cx, &runtime).await.unwrap()["not-a-source-path"]
                    .embedding_text,
                "hello",
            );
            assert_eq!(std::fs::read(&path).unwrap(), bytes);
            assert!(!root.exists());
            std::fs::write(&path, b"{broken\n").unwrap();
            assert!(read_append_documents(&cx, &runtime).await.is_err());
            assert!(!root.exists());

            // A missing --file names the file and points at the command line.
            let missing = parent.path().join("missing.jsonl");
            let runtime = runtime.with_cli_input(crate::CliInput {
                command: crate::CliCommand::AppendBatch,
                input_file: Some(missing.clone()),
                index_dir: Some(root.clone()),
                ..crate::CliInput::default()
            });
            let error = read_append_documents(&cx, &runtime)
                .await
                .expect_err("a missing --file must fail");
            assert!(
                matches!(
                    &error,
                    SearchError::InvalidConfig { field, value, .. }
                        if field == "cli.append_batch.file" && *value == missing.display().to_string()
                ),
                "{error:?}"
            );
            assert!(!root.exists());
        });
    }
}
