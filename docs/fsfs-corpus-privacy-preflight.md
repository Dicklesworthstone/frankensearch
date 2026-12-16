# fsfs Corpus Privacy Preflight v1

Issue: `bd-pkl0.7`

## Run the scan

Use a checkout build to review a corpus before indexing. No model cache or
existing store is required.

```sh
fsfs index ./project --privacy-preflight --exclude "private,vendor" --format json
```

The scan uses the indexer's discovery rules, including ignore files, mount
policy, exclusions and the configured store location. It runs once, even
when the configuration normally starts a watcher. It does not open the store,
download models, write an index or persist decisions. Use the same source,
configuration, `--exclude` and `--index-dir` when indexing.

Before returning counts, preflight repeats discovery with fresh ignore rules
and compares file membership and metadata. It reads document contents at most
once. Retry if the corpus changes during the scan. Each walk observes a live
tree, so changes after verification can still affect a later index build.

The JSON envelope contains `data.kind = "fsfs_corpus_privacy_scan"`.
Compare `data` across runs. The envelope timestamp changes. The summary
counts files, and `decisions` groups them by reason with one decision and
count per reason. An empty scan has zero totals and an empty decisions map.
Pruned directories contribute no descendants. Individual files skipped by
discovery count under `privacy.discovery.excluded` without a content read.

| Decision | What to do |
| --- | --- |
| `include` | No signal matched in the inspected text. Review your scope before indexing. |
| `skip` | Review exclusions, sensitive paths, private-key headers, supported credential shapes, email-like text and rejected file types. |
| `defer` | Review generated files, metadata-only candidates, PDFs, oversized binary candidates and text the scanner could not decode. |

The first applicable rule wins. Path and generated-file rules precede
content reads. Counts never include paths, snippets or content hashes.
Unreadable in-scope sources or invalid rules can fail the scan. Check the
exit status before using the result.

These recommendations are advisory. A later indexing command does not
apply them automatically. Add explicit exclusions for files you want to keep
out of the index. Detection is heuristic and can miss sensitive data or flag
benign examples. Preflight does not authorize exceptions.

For ordinary text files, ingestion checks the supplied bytes for private-key
armor even beyond the 8 KiB file-type probe. It skips recognized key material.
Preflight also flags a header alone, which can appear in parser examples
that ingestion accepts. Both cases use `privacy.secret.private_key`.
Previously published generations are unchanged. If an older build may have
indexed key material, exclude it and build a fresh store before searching.

## Required Signals

The v1 rule matrix covers:

- credential/token-like content
- private keys
- generated artifacts
- oversized binaries
- sensitive paths
- personal data

Each rule has a stable `privacy.*` reason code, a default include/skip/defer
decision, and a redaction action. User overrides are allowed only on rules that
explicitly opt in to overrides.

## File-level report contract

The file-level evidence format below is separate from the command's
aggregate scan. It requires at least one decision and a signal per file.

Every report is dry-run only:

- `dry_run = true`
- `destructive_cleanup_allowed = false`
- `raw_content_present = false` at both evidence and summary level
- include/skip/defer counts must match the emitted decisions
- approved overrides require a non-empty reason and expiry
- false-positive suppressions require a named suppressor

To check the file-level contract fixtures, run

```bash
scripts/check_fsfs_corpus_privacy_preflight.sh --mode all
```

## Validation Artifacts

- `schemas/fsfs-corpus-privacy-preflight-v1.schema.json`
- `schemas/fixtures/fsfs-corpus-privacy-preflight-contract-v1.json`
- `schemas/fixtures/fsfs-corpus-privacy-preflight-report-v1.json`
- `schemas/fixtures/fsfs-corpus-privacy-preflight-override-v1.json`
- `schemas/fixtures-invalid/fsfs-corpus-privacy-preflight-invalid-*.json`
- `crates/frankensearch-fsfs/tests/golden/fsfs_corpus_privacy_preflight_*_roundtrip_v1.golden.json`
