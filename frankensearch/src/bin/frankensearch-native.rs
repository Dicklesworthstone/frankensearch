//! Executable entry point for the identity-bound native hybrid pipeline.
//! Selection is an explicit, caller-owned receipt, never directory discovery.

#![forbid(unsafe_code)]
#![recursion_limit = "256"]

use std::collections::{BTreeSet, HashMap};
use std::error::Error;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use asupersync::runtime::RuntimeBuilder;
use asupersync::runtime::blocking_pool::BlockingPoolHandle;
use frankensearch::native_ann::builder::{
    NativeBuildPrecision, NativeBuildRetrieval, NativeBuiltHybridIndex, NativeIndexBuilder,
};
use frankensearch::{Cx, Embedder, IndexableDocument};
use frankensearch_core::generation::{ArtifactGenerationIdentityV1, GenerationComponentReceiptV1};
use frankensearch_index::native_hnsw::HnswParams;
use serde::{Deserialize, Serialize};

#[path = "native_cli/serve.rs"]
mod serve;

#[path = "native_cli/query.rs"]
mod query;

#[path = "native_cli/update.rs"]
mod update;

#[path = "native_cli/quality_completion.rs"]
mod quality_completion;

#[path = "native_cli/filter.rs"]
mod filter;

#[path = "native_cli/models.rs"]
mod models;

#[path = "native_cli/query_cache.rs"]
mod query_cache;

#[path = "native_cli/cohort.rs"]
mod cohort;

#[path = "native_cli/sharded.rs"]
mod sharded;

#[path = "native_cli/live.rs"]
mod live;

#[path = "native_cli/lexical.rs"]
mod lexical;

#[path = "native_cli/generation.rs"]
mod generation;

#[path = "native_cli/tests.rs"]
#[cfg(test)]
mod tests;

#[path = "native_cli/query_tuning_tests.rs"]
#[cfg(test)]
mod query_tuning_tests;

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

const SCHEMA: &str = "frankensearch.native.cli.v1";
const KEYWORD_SELECTION_SCHEMA: &str = "frankensearch.native.keyword-selection.v1";
const SELECTION_SCHEMA: &str = "frankensearch.native.selection.v1";
const MAX_RECORD_BYTES: usize = 16 * 1024 * 1024;
const MAX_INPUT_BYTES: usize = 256 * 1024 * 1024;
const MAX_DOCUMENTS: usize = 100_000;
const MAX_RECEIPT_BYTES: usize = 64 * 1024;
const MAX_OUTPUT_BYTES: usize = 16 * 1024 * 1024;
const HELP: &str = "frankensearch-native: native HNSW + FSVI v2 + Quill\n\n\
  authority-index / authority-complete-quality / authority-complete-fast /\n\
  authority-rebuild / authority-update /\n\
  authority-repair / authority-search / authority-export / authority-fetch / authority-serve /\n\
  authority-recover / authority-rollback:\n\
         fixed AUTHORITY generations, retained source, repair and warm stdio serving\n\
         (use authority-index --help for the complete command contract)\n\n\
  index  --index-dir NEW_DIR --receipt NEW_JSON [--input JSONL]\n\
         [--lexical-only | semantic options below]\n\
         [--model-dir DIR] [--fast-only] [--exact] [--batch-size N] [--shard-size N]\n\
  fetch  --receipt JSON --doc-id ID [--doc-id ID ...] [--offset-bytes N] [--max-bytes N]\n\
         [--include-metadata] [--filter JSON] (up to 32 documents, no model required)\n\
  export --receipt JSON [--after-id ID] [--limit N]\n\
         Write original documents as index JSONL in ID order. Resume after the last emitted ID.\n\
  search --receipt JSON --query TEXT [--model-dir DIR]\n\
         [--mode full|fast|quality] [--limit N] [--stream] [--filter JSON]\n\
         [--timeout-ms N] [--reranker-dir DIR | --registered-reranker-dir DIR] [--rerank-window N]\n\
         [--lexical-only (no model options, --mode, or reranking)]\n\
  serve  --receipt JSON [--model-dir DIR] [--mode full|fast|quality] [--limit N]\n\
         [--allow-activation] [--allow-updates] [--filter JSON] [--timeout-ms N]\n\
         [--allow-model-migration (sealed model replacement or quality completion)]\n\
         [--reranker-dir DIR | --registered-reranker-dir DIR] [--rerank-window N]\n\
         [--query-cache-entries N (0..1024 per model, default 0)]\n\
         [--lexical-only (model-free; --allow-activation enables receipt switching;\n\
           --allow-updates permits edits to standalone keyword receipts)]\n\n\
  update --receipt OLD_JSON --index-dir NEW_DIR --new-receipt NEW_JSON\n\
         [--input JSONL] [--replace-source] [--lexical-only | --model-dir DIR] [--batch-size N]\n\
         [--shard-size N (required for sharded receipts)]\n\n\
  rebuild --receipt OLD_JSON --index-dir NEW_DIR --new-receipt NEW_JSON [--lexical-only]\n\
          [--model-dir DIR] [--fast-only] [--exact] [--batch-size N]\n\
          [--shard-size N (semantic output; required for sharded predecessors)]\n\n\
  complete-quality --receipt FAST_JSON --index-dir NEW_DIR --new-receipt NEW_JSON\n\
          [--model-dir DIR] [--quality-exact] [--batch-size N]\n\
          [--shard-size N (required for sharded receipts)]\n\n\
Quality options (not with --lexical-only):\n\
  --quality-backend onnx|native-int8|native-f32|native-multilingual\n\
  --quality-model-dir DIR (required for native; exact verified model directory)\n\
The default backend is always onnx; native-only builds require explicit native selection.\n\n\
Full-mode query tuning (search/serve, not with --lexical-only):\n\
  --full-query JSON (one fixed policy for every full-mode request)\n\
  Fields: candidate_multiplier (1..100, default 3), fast_ef/quality_ef\n\
  (1..1000000 or null), rrf_k (default 60), lexical_weight/semantic_weight\n\
  (positive, default 1), quality_weight (0..1, default 0.7).\n\
  Example: --full-query '{\"candidate_multiplier\":5,\"quality_ef\":128}'\n\
  Fast/quality-only serve requests retain their ordinary policy. Tuned full\n\
  queries use progressive candidate reuse, including buffered collection.\n\n\
Reranking supports fast, quality and full requests on single and sharded cohorts.\n\
Use --registered-reranker-dir for verified MS MARCO or --reranker-dir for custom weights.\n\
Fast/quality use only the selected query model, then lazily rerank retained source.\n\
The original query deadline covers all requested phases.\n\n\
Input: one {\"id\":\"...\",\"content\":\"...\",\"title\":null,\"metadata\":{}} per line.\n\
Updates use op=upsert with those fields, or {\"op\":\"delete\",\"id\":\"...\"}.\n\
The last update for an ID wins; every input record must be valid.\n\
Use update --lexical-only to persist edits to a keyword corpus.\n\
With update --replace-source, supply index documents with unique IDs. Omitted\n\
IDs are removed from the successor; an empty inventory selects zero documents.\n\
Omit --input to read stdin. Content is passed to the models without hidden\n\
canonicalization; prepare/chunk documents explicitly. IDs must be unique.\n\
Index --lexical-only builds a keyword corpus without models. Search or serve it\n\
  with --lexical-only, or rebuild it with models for semantic retrieval.\n\
Semantic models are local-only. Both tiers are required for semantic builds\n\
unless index/rebuild --fast-only is explicit. Native HNSW is used unless --exact.\n\
Index creates a new directory and a new trusted selection receipt. Keep that\n\
receipt outside the immutable index; search never discovers or repairs one.\n\
Rebuild authenticates retained sources without opening old search artifacts.\n\
Use --lexical-only to restore keyword search from any receipt without models.\n\
A semantic rebuild re-embeds every document from the retained source.\n\
Complete-quality admits a fast-only selection, preserves its fast vectors and\n\
retrieval policy, and embeds an independent quality tier for every retained\n\
document. --quality-exact changes only the new quality tier's retrieval policy.\n\
The old selection remains unchanged; use the new receipt to serve both tiers.\n\
Stdout is JSON. This command does not change fsfs stores or CURRENT pointers.\n";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Command {
    Index,
    Search,
    Fetch,
    Export,
    Serve,
    Update,
    Rebuild,
    CompleteQuality,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Mode {
    Full,
    Fast,
    Quality,
}

impl Mode {
    fn parse(text: &str) -> Result<Self> {
        match text {
            "full" => Ok(Self::Full),
            "fast" => Ok(Self::Fast),
            "quality" => Ok(Self::Quality),
            _ => Err(bad("mode must be full, fast, or quality")),
        }
    }
}

#[derive(Debug)]
#[allow(clippy::struct_excessive_bools)]
struct Options {
    command: Command,
    fetch_windows: Vec<serve::source::DocumentRequest>,
    after_id: Option<String>,
    receipt: PathBuf,
    new_receipt: Option<PathBuf>,
    directory: Option<PathBuf>,
    input: Option<PathBuf>,
    replace_source: bool,
    models: Option<PathBuf>,
    quality: models::QualityOptions,
    query: Option<String>,
    mode: Mode,
    limit: usize,
    batch_size: usize,
    shard_size: Option<usize>,
    fast_only: bool,
    exact: bool,
    stream: bool,
    lexical_only: bool,
    activation: serve::ActivationPermission,
    allow_updates: bool,
    allow_model_migration: bool,
    filter: Option<filter::Filter>,
    timeout_ms: Option<u64>,
    reranker: Option<query::RerankerSource>,
    rerank_window: usize,
    full_query: Option<query::FullQuery>,
    query_cache: query_cache::Config,
}

impl Options {
    fn parse(args: impl IntoIterator<Item = String>) -> Result<Option<Self>> {
        let mut args = args.into_iter();
        let Some(command) = args.next() else {
            return Ok(None);
        };
        if matches!(command.as_str(), "--help" | "-h" | "help") {
            return Ok(None);
        }
        let command = match command.as_str() {
            "index" => Command::Index,
            "search" => Command::Search,
            "fetch" => Command::Fetch,
            "export" => Command::Export,
            "serve" => Command::Serve,
            "update" => Command::Update,
            "rebuild" => Command::Rebuild,
            "complete-quality" => Command::CompleteQuality,
            _ => {
                return Err(bad(
                    "expected index, search, fetch, export, serve, update, rebuild, or complete-quality; use --help",
                ));
            }
        };
        let mut options = Self {
            command,
            fetch_windows: Vec::new(),
            after_id: None,
            receipt: PathBuf::new(),
            new_receipt: None,
            directory: None,
            input: None,
            replace_source: false,
            models: None,
            quality: models::QualityOptions::default(),
            query: None,
            mode: Mode::Full,
            limit: if command == Command::Export {
                MAX_DOCUMENTS
            } else {
                10
            },
            batch_size: 16,
            shard_size: None,
            fast_only: false,
            exact: false,
            stream: false,
            lexical_only: false,
            activation: serve::ActivationPermission::Disabled,
            allow_updates: false,
            allow_model_migration: false,
            filter: None,
            timeout_ms: None,
            reranker: None,
            rerank_window: 50,
            full_query: None,
            query_cache: query_cache::Config::default(),
        };
        let mut fetch_ids = Vec::new();
        let mut offset_bytes = 0;
        let mut max_bytes = serve::source::DocumentRequest::default_bytes();
        let mut include_metadata = false;
        let mut seen = BTreeSet::new();
        while let Some(flag) = args.next() {
            if flag == "--help" || flag == "-h" {
                return Ok(None);
            }
            let repeatable = command == Command::Fetch && flag == "--doc-id";
            if !seen.insert(flag.clone()) && !repeatable {
                return Err(bad("an option may only be supplied once"));
            }
            if command == Command::Export
                && !matches!(flag.as_str(), "--receipt" | "--after-id" | "--limit")
            {
                return Err(bad("export accepts --receipt, --after-id, and --limit"));
            }
            match flag.as_str() {
                "--limit" if command == Command::Export => {
                    options.limit = positive(&value(&mut args)?, MAX_DOCUMENTS)?;
                }
                "--after-id" if command == Command::Export => {
                    let id = args
                        .next()
                        .ok_or_else(|| bad("--after-id requires a document ID"))?;
                    if id.trim().is_empty() || id.contains('\0') || id.len() > usize::from(u16::MAX)
                    {
                        return Err(bad(
                            "export cursor must be a nonblank, NUL-free ID of at most 65535 bytes",
                        ));
                    }
                    options.after_id = Some(id);
                }
                "--doc-id" if command == Command::Fetch => {
                    if fetch_ids.len() == serve::source::MAX_DOCUMENTS {
                        return Err(bad("fetch accepts at most 32 document IDs"));
                    }
                    fetch_ids.push(
                        args.next()
                            .ok_or_else(|| bad("fetch requires a document ID"))?,
                    );
                }
                "--offset-bytes" if command == Command::Fetch => {
                    offset_bytes = value(&mut args)?
                        .parse()
                        .map_err(|_| bad("fetch offset must be an unsigned byte count"))?;
                }
                "--max-bytes" if command == Command::Fetch => {
                    max_bytes = positive(&value(&mut args)?, serve::source::MAX_CONTENT_BYTES)?;
                }
                "--include-metadata" if command == Command::Fetch => include_metadata = true,
                "--fast-only" if matches!(command, Command::Index | Command::Rebuild) => {
                    options.fast_only = true;
                }
                "--exact" if matches!(command, Command::Index | Command::Rebuild) => {
                    options.exact = true;
                }
                "--quality-exact" if command == Command::CompleteQuality => {
                    options.exact = true;
                }
                "--stream" if command == Command::Search => options.stream = true,
                "--lexical-only"
                    if matches!(
                        command,
                        Command::Index
                            | Command::Search
                            | Command::Serve
                            | Command::Update
                            | Command::Rebuild
                    ) =>
                {
                    options.lexical_only = true;
                }
                "--allow-activation" if command == Command::Serve => {
                    options.activation = serve::ActivationPermission::Enabled;
                }
                "--allow-updates" if command == Command::Serve => options.allow_updates = true,
                "--allow-model-migration" if command == Command::Serve => {
                    options.allow_model_migration = true;
                }
                "--receipt" => options.receipt = PathBuf::from(value(&mut args)?),
                "--new-receipt"
                    if matches!(
                        command,
                        Command::Update | Command::Rebuild | Command::CompleteQuality
                    ) =>
                {
                    options.new_receipt = Some(PathBuf::from(value(&mut args)?));
                }
                "--model-dir" if command != Command::Fetch => {
                    options.models = Some(PathBuf::from(value(&mut args)?));
                }
                "--quality-backend" if command != Command::Fetch => {
                    options.quality.backend =
                        Some(models::QualityBackend::parse(&value(&mut args)?)?);
                }
                "--quality-model-dir" if command != Command::Fetch => {
                    options.quality.directory = Some(PathBuf::from(value(&mut args)?));
                }
                "--index-dir"
                    if matches!(
                        command,
                        Command::Index
                            | Command::Update
                            | Command::Rebuild
                            | Command::CompleteQuality
                    ) =>
                {
                    options.directory = Some(PathBuf::from(value(&mut args)?));
                }
                "--replace-source" if command == Command::Update => options.replace_source = true,
                "--input" if matches!(command, Command::Index | Command::Update) => {
                    options.input = Some(PathBuf::from(value(&mut args)?));
                }
                "--batch-size"
                    if matches!(
                        command,
                        Command::Index
                            | Command::Update
                            | Command::Rebuild
                            | Command::CompleteQuality
                    ) =>
                {
                    options.batch_size = positive(&value(&mut args)?, 256)?;
                }
                "--shard-size"
                    if matches!(
                        command,
                        Command::Index
                            | Command::Update
                            | Command::Rebuild
                            | Command::CompleteQuality
                    ) =>
                {
                    options.shard_size = Some(positive(&value(&mut args)?, MAX_DOCUMENTS)?);
                }
                "--query" if command == Command::Search => options.query = Some(value(&mut args)?),
                "--mode" if matches!(command, Command::Search | Command::Serve) => {
                    options.mode = Mode::parse(&value(&mut args)?)?;
                }
                "--limit" if matches!(command, Command::Search | Command::Serve) => {
                    options.limit = positive(&value(&mut args)?, 1_000)?;
                }
                "--timeout-ms" if matches!(command, Command::Search | Command::Serve) => {
                    let milliseconds = value(&mut args)?
                        .parse::<u64>()
                        .map_err(|_| bad("timeout must be an integer number of milliseconds"))?;
                    query::validate_timeout(Some(milliseconds))?;
                    options.timeout_ms = Some(milliseconds);
                }
                "--reranker-dir" | "--registered-reranker-dir"
                    if matches!(command, Command::Search | Command::Serve) =>
                {
                    query::RerankerSource::select(&mut options.reranker, &flag, value(&mut args)?)?;
                }
                "--rerank-window" if matches!(command, Command::Search | Command::Serve) => {
                    options.rerank_window = positive(&value(&mut args)?, 1_000)?;
                }
                "--filter"
                    if matches!(command, Command::Search | Command::Serve | Command::Fetch) =>
                {
                    options.filter = Some(filter::Filter::parse(&value(&mut args)?)?);
                }
                "--full-query" if matches!(command, Command::Search | Command::Serve) => {
                    options.full_query = Some(query::FullQuery::parse(&value(&mut args)?)?);
                }
                "--query-cache-entries" if command == Command::Serve => {
                    options.query_cache = query_cache::Config::parse(&value(&mut args)?)?;
                }
                _ => return Err(bad("unknown or inapplicable option; use --help")),
            }
        }
        if options.receipt.as_os_str().is_empty() {
            return Err(bad("--receipt is required"));
        }
        if command == Command::Fetch {
            for id in fetch_ids {
                options
                    .fetch_windows
                    .push(serve::source::DocumentRequest::new(
                        id,
                        offset_bytes,
                        max_bytes,
                        include_metadata,
                    )?);
            }
            serve::source::DocumentRequest::validate_many(&options.fetch_windows)?;
        }
        if options.lexical_only
            && [
                "--fast-only",
                "--exact",
                "--batch-size",
                "--shard-size",
                "--model-dir",
                "--quality-backend",
                "--quality-model-dir",
                "--mode",
                "--reranker-dir",
                "--registered-reranker-dir",
                "--rerank-window",
                "--allow-model-migration",
                "--full-query",
                "--query-cache-entries",
            ]
            .iter()
            .any(|flag| seen.contains(*flag))
        {
            return Err(bad(
                "--lexical-only cannot be combined with vector, model, reranking, or model-migration options",
            ));
        }
        options.quality.validate_usage(!options.fast_only)?;
        if command == Command::Search && options.full_query.is_some() && options.mode != Mode::Full
        {
            return Err(bad("--full-query requires search --mode full"));
        }
        if seen.contains("--rerank-window") && options.reranker.is_none() {
            return Err(bad("--rerank-window requires a reranker directory"));
        }
        if matches!(
            command,
            Command::Index | Command::Update | Command::Rebuild | Command::CompleteQuality
        ) && options.directory.is_none()
        {
            return Err(bad(
                "index/update/rebuild/complete-quality requires --index-dir pointing to a NEW directory",
            ));
        }
        if matches!(
            command,
            Command::Update | Command::Rebuild | Command::CompleteQuality
        ) && options.new_receipt.is_none()
        {
            return Err(bad(
                "update/rebuild/complete-quality requires --new-receipt pointing to a NEW file",
            ));
        }
        if command == Command::Search {
            let query = options
                .query
                .as_deref()
                .ok_or_else(|| bad("search requires --query"))?;
            validate_query(query)?;
        }
        Ok(Some(options))
    }
}

fn value(args: &mut impl Iterator<Item = String>) -> Result<String> {
    let value = args.next().ok_or_else(|| bad("missing option value"))?;
    if value.is_empty() || value.starts_with("--") {
        return Err(bad("missing or empty option value"));
    }
    Ok(value)
}

fn positive(value: &str, maximum: usize) -> Result<usize> {
    let value: usize = value
        .parse()
        .map_err(|_| bad("expected a positive integer"))?;
    if value == 0 || value > maximum {
        return Err(bad("integer option is outside its supported range"));
    }
    Ok(value)
}

fn validate_query(query: &str) -> Result<()> {
    if query.trim().is_empty() || query.len() > 64 * 1024 || query.contains('\0') {
        return Err(bad("query must be nonblank, NUL-free, and at most 64 KiB"));
    }
    Ok(())
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct DocumentInput {
    id: String,
    content: String,
    title: Option<String>,
    #[serde(default)]
    metadata: HashMap<String, String>,
}

impl DocumentInput {
    fn into_document(self, ids: &mut BTreeSet<String>) -> Result<IndexableDocument> {
        if self.id.trim().is_empty()
            || self.id.contains('\0')
            || self.id.len() > usize::from(u16::MAX)
            || !ids.insert(self.id.clone())
        {
            return Err(bad(
                "IDs must be unique, nonblank, NUL-free, and at most 65535 bytes",
            ));
        }
        let mut document = IndexableDocument::new(self.id, self.content);
        document.title = self.title;
        document.metadata = self.metadata;
        Ok(document)
    }
}

fn read_documents(reader: &mut impl BufRead) -> Result<Vec<IndexableDocument>> {
    let mut documents = Vec::new();
    let mut ids = BTreeSet::new();
    let mut record = Vec::new();
    let mut total = 0_usize;
    let mut line = 0_usize;
    loop {
        record.clear();
        let count = (&mut *reader)
            .take(MAX_RECORD_BYTES as u64 + 1)
            .read_until(b'\n', &mut record)?;
        if count == 0 {
            break;
        }
        line += 1;
        total = total
            .checked_add(count)
            .ok_or_else(|| bad("input byte count overflow"))?;
        if record.len() > MAX_RECORD_BYTES || total > MAX_INPUT_BYTES {
            return Err(bad(
                "input exceeds its 16 MiB record or 256 MiB stream limit",
            ));
        }
        if record.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        let input: DocumentInput = serde_json::from_slice(&record).map_err(|error| {
            bad(&format!(
                "invalid document on line {line} ({:?} at column {})",
                error.classify(),
                error.column(),
            ))
        })?;
        let document = input
            .into_document(&mut ids)
            .map_err(|error| bad(&format!("line {line}: {error}")))?;
        if documents.len() == MAX_DOCUMENTS {
            return Err(bad("input exceeds the 100000-document limit"));
        }
        documents.push(document);
    }
    Ok(documents)
}

#[derive(Clone)]
struct Models {
    fast: Arc<dyn Embedder>,
    quality: Option<Arc<dyn Embedder>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SnapshotReceipt {
    byte_len: u64,
    sha256: [u8; 32],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Selection {
    schema: String,
    directory: PathBuf,
    generation: ArtifactGenerationIdentityV1,
    snapshot: SnapshotReceipt,
    documents: usize,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    fast_producer: String,
    quality_producer: Option<String>,
}

impl Selection {
    fn read(path: &Path) -> Result<Self> {
        if !fs::symlink_metadata(path)?.is_file() {
            return Err(bad(
                "the trusted receipt must be a regular non-symlink file",
            ));
        }
        let mut bytes = Vec::new();
        File::open(path)?
            .take(MAX_RECEIPT_BYTES as u64 + 1)
            .read_to_end(&mut bytes)?;
        if bytes.len() > MAX_RECEIPT_BYTES {
            return Err(bad("selection receipt exceeds 64 KiB"));
        }
        let selection: Self = serde_json::from_slice(&bytes).map_err(|_| {
            bad("invalid selection receipt; use the original successful index receipt")
        })?;
        if !matches!(
            selection.schema.as_str(),
            SELECTION_SCHEMA | sharded::SELECTION_SCHEMA | KEYWORD_SELECTION_SCHEMA
        ) || (selection.schema == KEYWORD_SELECTION_SCHEMA) != selection.fast_producer.is_empty()
            || (selection.schema == KEYWORD_SELECTION_SCHEMA
                && selection.quality_producer.is_some())
            || !selection.directory.is_absolute()
            || selection.documents > MAX_DOCUMENTS
        {
            return Err(bad(
                "invalid selection schema, directory, or document count",
            ));
        }
        selection.generation.validate()?;
        Ok(selection)
    }

    async fn open(&self, cx: &Cx, models: Models) -> Result<NativeBuiltHybridIndex> {
        if self.schema != SELECTION_SCHEMA {
            return Err(bad(
                "this receipt selects a sharded layout, not an ordinary native index",
            ));
        }
        self.admit_models(&models)?;
        let expected = GenerationComponentReceiptV1 {
            byte_len: self.snapshot.byte_len,
            sha256: self.snapshot.sha256,
        };
        let index = NativeBuiltHybridIndex::open_selected(
            cx,
            &self.directory,
            &expected,
            models.fast,
            models.quality,
        )
        .await?;
        if index.vectors().documents().len() != self.documents
            || index.vectors().fast().index().owner_witness().generation != self.generation
        {
            return Err(bad(
                "reopened generation differs from the trusted selection",
            ));
        }
        Ok(index)
    }

    fn admit_models(&self, models: &Models) -> Result<()> {
        if models.fast.identity()?.fingerprint() != self.fast_producer
            || models
                .quality
                .as_ref()
                .map(|model| model.identity().map(|identity| identity.fingerprint()))
                .transpose()?
                != self.quality_producer
        {
            return Err(bad(
                "local producers differ from the trusted selection; no model substitution is permitted",
            ));
        }
        Ok(())
    }
}

fn new_path(path: &Path) -> Result<PathBuf> {
    let name = path
        .file_name()
        .ok_or_else(|| bad("destination must name a new file or directory"))?;
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let parent = fs::canonicalize(parent)?;
    // A NEW leaf can still corrupt an existing sealed ancestor's inventory.
    // Resolve parent aliases first and refuse known native/fsfs seal markers.
    for ancestor in parent.ancestors() {
        for marker in [
            "native.hybrid.json",
            "native.snapshot.json",
            "native.sharded.json",
            "native.sharded-hybrid.json",
            "native.keyword.json",
            "FSFS-BUNDLE.json",
            "AUTHORITY",
        ] {
            match fs::symlink_metadata(ancestor.join(marker)) {
                Ok(_) => {
                    return Err(bad(
                        "destination is inside a sealed index; choose a sibling path",
                    ));
                }
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => return Err(error.into()),
            }
        }
    }
    let path = parent.join(name);
    match fs::symlink_metadata(&path) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(path),
        Err(error) => Err(error.into()),
        Ok(_) => Err(bad(
            "destination already exists; existing generations and receipts are never overwritten",
        )),
    }
}

fn new_generation(sequence: u64) -> Result<ArtifactGenerationIdentityV1> {
    // Native snapshot sealing supports Linux/macOS. Read OS entropy without
    // adding a random-number dependency or deriving identities from wall clocks.
    let mut nonce = [0_u8; 16];
    File::open("/dev/urandom")?.read_exact(&mut nonce)?;
    Ok(ArtifactGenerationIdentityV1::new(sequence, nonce)?)
}

async fn build(
    cx: &Cx,
    options: &Options,
    directory: &Path,
    documents: Vec<IndexableDocument>,
    models: Models,
) -> Result<(NativeBuiltHybridIndex, Selection)> {
    let generation = new_generation(1)?;
    build_with_generation(cx, options, directory, generation, documents, models).await
}

// Fresh indexing and source recovery use one complete build/seal path. Recovery
// supplies a strictly newer generation; it never calls the incremental reuse path.
async fn build_with_generation(
    cx: &Cx,
    options: &Options,
    directory: &Path,
    generation: ArtifactGenerationIdentityV1,
    documents: Vec<IndexableDocument>,
    models: Models,
) -> Result<(NativeBuiltHybridIndex, Selection)> {
    let fast_producer = models.fast.identity()?.fingerprint();
    let quality_producer = models
        .quality
        .as_ref()
        .map(|model| model.identity().map(|identity| identity.fingerprint()))
        .transpose()?;
    let index = configured_builder(options, directory, generation, documents, models)?
        .build_hybrid(cx)
        .await?;
    let snapshot = index.seal_for_reopen(cx)?;
    let selection = Selection {
        schema: SELECTION_SCHEMA.to_owned(),
        directory: index.vectors().directory().to_path_buf(),
        generation,
        snapshot: SnapshotReceipt {
            byte_len: snapshot.byte_len,
            sha256: snapshot.sha256,
        },
        documents: index.vectors().documents().len(),
        fast_producer,
        quality_producer,
    };
    Ok((index, selection))
}

// Both layouts use the same model, precision, graph and input-batch policy.
// The library owns the actual partitioning, complete build and admission.
fn configured_builder(
    options: &Options,
    directory: &Path,
    generation: ArtifactGenerationIdentityV1,
    documents: Vec<IndexableDocument>,
    models: Models,
) -> Result<NativeIndexBuilder> {
    let retrieval = if options.exact {
        NativeBuildRetrieval::Exact
    } else {
        NativeBuildRetrieval::Hnsw {
            params: HnswParams::default(),
            seed: 42,
        }
    };
    let mut builder = NativeIndexBuilder::new(directory, generation, models.fast)?
        .with_batch_size(options.batch_size)?
        .with_max_batch_input_bytes(MAX_RECORD_BYTES)?
        .with_fast_storage(NativeBuildPrecision::F32, retrieval)
        .add_documents(documents);
    if let Some(quality) = models.quality {
        builder = builder
            .with_quality_embedder(quality)?
            .with_quality_storage(NativeBuildPrecision::F32, retrieval)?;
    }
    Ok(builder)
}

fn save_selection(selection: &Selection, path: &Path) -> Result<()> {
    let bytes = encode(selection, MAX_RECEIPT_BYTES)?;
    write_new_receipt(path, |file| file.write_all(&bytes))?;
    Ok(())
}

// A receipt selects a sealed generation. Publish its name only after its bytes
// are durable. A hard link in the same directory gives no-replace semantics
// on both Linux and macOS even when two independent publishers race.
fn write_new_receipt(
    path: &Path,
    write: impl FnOnce(&mut File) -> io::Result<()>,
) -> io::Result<()> {
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let directory = File::open(parent)?;
    let mut nonce = [0; 16];
    File::open("/dev/urandom")?.read_exact(&mut nonce)?;
    let staging = parent.join(format!(
        ".native-receipt-{:032x}.tmp",
        u128::from_be_bytes(nonce)
    ));
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(&staging)?;
    let published = write(&mut file)
        .and_then(|()| file.sync_all())
        .and_then(|()| fs::hard_link(&staging, path));
    let cleanup = fs::remove_file(&staging);
    published?;
    directory.sync_all()?;
    cleanup
}

#[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
#[test]
fn failed_or_competing_receipt_writes_never_expose_a_partial_selection() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("selection.json");
    let error = write_new_receipt(&path, |file| {
        file.write_all(b"{")?;
        assert!(!path.try_exists()?);
        Err(io::Error::other("injected write failure"))
    })
    .unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::Other);
    assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);

    // The inner publisher wins after the outer has written its first byte.
    // The loser must leave the winner's complete file in place.
    let error = write_new_receipt(&path, |file| {
        file.write_all(b"{")?;
        write_new_receipt(&path, |winner| winner.write_all(b"winner\n"))?;
        file.write_all(b"}")
    })
    .unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::AlreadyExists);
    assert_eq!(fs::read(&path).unwrap().as_slice(), b"winner\n");
    assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
}

#[cfg(test)]
async fn search(
    index: &NativeBuiltHybridIndex,
    cx: &Cx,
    query: &str,
    mode: Mode,
    limit: usize,
    filters: filter::Filters<'_>,
) -> Result<serde_json::Value> {
    validate_query(query)?;
    filter::Query::prepare(index, cx, filters)?
        .search(cx, query, mode, limit)
        .await
}

async fn execute(
    cx: &Cx,
    options: Options,
    output: &mut impl Write,
    pool: Option<BlockingPoolHandle>,
) -> Result<()> {
    // Native builders inherit the same caller-owned lane used for model and
    // query work, including warm updates and replacement-model builds. Refuse
    // a stopped lane before opening input, creating paths or loading models.
    let context =
        if options.lexical_only || matches!(options.command, Command::Export | Command::Fetch) {
            cx.clone()
        } else {
            execution_context(cx, pool)?
        };
    let cx = &context;
    let pool = cx.blocking_pool_handle();
    match options.command {
        Command::Fetch => serve::source::fetch_selected(cx, &options, output),
        Command::Export => {
            let selection = Selection::read(&options.receipt)?;
            let source = update::source_selection(cx, &selection)?;
            let documents = source.read_page(cx, options.after_id.as_deref(), options.limit)?;
            generation::write_export(cx, &documents, MAX_INPUT_BYTES, output)
        }
        Command::Search if options.lexical_only => lexical::execute(cx, &options, output).await,
        Command::Serve if options.lexical_only => {
            lexical::serve_with_io(cx, &options, &mut io::stdin().lock(), output).await
        }
        Command::Update => update::execute(cx, &options, output, pool).await,
        Command::Rebuild => update::rebuild(cx, &options, output, pool).await,
        Command::CompleteQuality => quality_completion::execute(cx, &options, output, pool).await,
        Command::Index => {
            let directory = new_path(
                options
                    .directory
                    .as_deref()
                    .ok_or_else(|| bad("missing index directory"))?,
            )?;
            let receipt = new_path(&options.receipt)?;
            // Freeze both destinations before reading stdin or initializing models.
            if receipt.starts_with(&directory) || directory.starts_with(&receipt) {
                return Err(bad(
                    "the trusted receipt and immutable index must not overlap",
                ));
            }
            let documents = match &options.input {
                Some(path) => read_documents(&mut BufReader::new(File::open(path)?))?,
                None => read_documents(&mut io::stdin().lock())?,
            };
            if let Some(size) = options.shard_size {
                sharded::validate_size(size, documents.len())?;
            }
            let selection = if options.lexical_only {
                lexical::build(cx, &directory, new_generation(1)?, documents).await?
            } else {
                let models = models::load(
                    cx,
                    options.models.as_deref(),
                    !options.fast_only,
                    &options.quality,
                    pool,
                )?;
                if let Some(size) = options.shard_size {
                    sharded::build(cx, &options, &directory, documents, models, size)
                        .await?
                        .1
                } else {
                    build(cx, &options, &directory, documents, models).await?.1
                }
            };
            save_selection(&selection, &receipt)?;
            emit(
                output,
                &serde_json::json!({
                    "schema": SCHEMA, "ok": true, "event": "indexed", "receipt": receipt,
                    "selection": selection,
                }),
            )
        }
        Command::Search | Command::Serve => {
            // Ordinary requests retain startup models. Only the separate
            // startup migration grant permits explicitly selected replacements;
            // both old and new native models use this caller-owned pool.
            let selection = Selection::read(&options.receipt)?;
            if selection.schema == KEYWORD_SELECTION_SCHEMA {
                return Err(bad(
                    "use --lexical-only to search this keyword index, or rebuild it with embedding models",
                ));
            }
            let rerank = query::Rerank::load(
                cx,
                options.reranker.as_ref(),
                options.rerank_window,
                pool.clone(),
            )
            .await?;
            let models = models::load(
                cx,
                options.models.as_deref(),
                selection.quality_producer.is_some(),
                &options.quality,
                pool.clone(),
            )?;
            let models = options.query_cache.wrap(cx, models)?;
            let index = sharded::Opened::open(cx, &selection, models).await?;
            // Index/model admission is startup work. Each accepted query starts
            // its own total budget after that, before scoping or provider work.
            let mut policy = query::Policy::new(cx, options.timeout_ms)?;
            policy.rerank = rerank;
            policy.full_query = options.full_query;
            policy.query_pool = pool.clone();
            if options.command == Command::Serve {
                let live = live::Serving::new(cx, index)?;
                let controls = serve::Controls {
                    activation: options.activation == serve::ActivationPermission::Enabled,
                    updates: options.allow_updates,
                };
                let controls = if options.allow_model_migration {
                    controls.with_model_migrations(pool)
                } else {
                    controls.into()
                };
                let controls = controls.with_query_cache(options.query_cache);
                return Box::pin(serve::run_with_controls(
                    live.borrow(),
                    cx,
                    &mut io::stdin().lock(),
                    output,
                    (options.mode, options.limit),
                    controls,
                    options.filter.as_ref(),
                    &policy,
                ))
                .await;
            }
            if options.stream {
                let request = serve::Request {
                    id: None,
                    query: options.query.ok_or_else(|| bad("missing query"))?,
                    mode: Some(options.mode),
                    limit: Some(options.limit),
                    filter: options.filter,
                    timeout_ms: None,
                };
                return if Box::pin(serve::stream_one(
                    index.borrow(),
                    cx,
                    &request,
                    1,
                    (options.mode, options.limit),
                    output,
                    None,
                    &policy,
                ))
                .await?
                {
                    Ok(())
                } else {
                    Err(bad(
                        "search did not complete all requested phases; see terminal frame",
                    ))
                };
            }
            let page = Box::pin(query::buffered(
                index.borrow(),
                cx,
                options
                    .query
                    .as_deref()
                    .ok_or_else(|| bad("missing query"))?,
                options.mode,
                options.limit,
                [None, options.filter.as_ref()],
                &policy,
            ))
            .await?;
            emit(output, &page)
        }
    }
}

fn execution_context(cx: &Cx, pool: Option<BlockingPoolHandle>) -> Result<Cx> {
    if cx.checkpoint().is_err() || cx.is_cancel_requested() {
        return Err(frankensearch::SearchError::Cancelled {
            phase: "native_cli.execution".to_owned(),
            reason: "native command was cancelled before execution".to_owned(),
        }
        .into());
    }
    let pool = pool.or_else(|| cx.blocking_pool_handle());
    if pool.as_ref().is_some_and(BlockingPoolHandle::is_shutdown) {
        return Err(frankensearch::SearchError::SubsystemError {
            subsystem: "native_cli.execution",
            source: "the caller-owned native execution pool is shut down".into(),
        }
        .into());
    }
    Ok(cx.clone().with_blocking_pool_handle(pool))
}

struct LimitedBuffer {
    bytes: Vec<u8>,
    limit: usize,
}

impl Write for LimitedBuffer {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.len() > self.limit.saturating_sub(self.bytes.len()) {
            return Err(io::Error::other("JSON output exceeds its byte limit"));
        }
        self.bytes.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn encode(value: &impl Serialize, limit: usize) -> Result<Vec<u8>> {
    let mut buffer = LimitedBuffer {
        bytes: Vec::new(),
        limit,
    };
    serde_json::to_writer(&mut buffer, value)?;
    buffer.write_all(b"\n")?;
    Ok(buffer.bytes)
}

fn emit(output: &mut impl Write, value: &impl Serialize) -> Result<()> {
    let bytes = encode(value, MAX_OUTPUT_BYTES)?;
    output.write_all(&bytes)?;
    output.flush()?;
    Ok(())
}

fn bad(message: &str) -> Box<dyn Error + Send + Sync> {
    Box::new(io::Error::new(
        io::ErrorKind::InvalidInput,
        message.to_owned(),
    ))
}

fn run() -> Result<()> {
    let args = std::env::args_os()
        .skip(1)
        .map(|value| {
            value
                .into_string()
                .map_err(|_| bad("command arguments must be UTF-8"))
        })
        .collect::<Result<Vec<_>>>()?;
    if args
        .first()
        .is_some_and(|command| generation::is_command(command))
    {
        return generation::run(args);
    }
    let Some(options) = Options::parse(args)? else {
        io::stdout().lock().write_all(HELP.as_bytes())?;
        return Ok(());
    };
    if !cfg!(any(target_os = "linux", target_os = "macos")) {
        return Err(bad(
            "native selected snapshots currently require Linux or macOS",
        ));
    }
    let runtime = RuntimeBuilder::current_thread()
        .blocking_threads(0, 2)
        .build()?;
    let pool = runtime.blocking_handle();
    runtime.block_on(async move {
        let cx = Cx::current().ok_or_else(|| bad("runtime did not install a root context"))?;
        Box::pin(execute(&cx, options, &mut io::stdout().lock(), pool)).await
    })
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            let mut payload = generation::publication_failure(error.as_ref())
                .unwrap_or_else(|| query::failure(error.as_ref()));
            payload["schema"] = serde_json::json!(SCHEMA);
            payload["ok"] = serde_json::json!(false);
            payload["event"] = serde_json::json!("error");
            let _ = emit(&mut io::stderr().lock(), &payload);
            ExitCode::FAILURE
        }
    }
}
