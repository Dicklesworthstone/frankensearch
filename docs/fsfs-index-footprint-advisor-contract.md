# fsfs Index Footprint Advisor Contract

Use a source build and the same model directory and configuration as your index.
Replace `STORE` with the complete-generation store that contains `FSFS-CURRENT`.

```bash
fsfs status --footprint --index-dir STORE --format json
```

The default table shows bytes and suggested actions. JSON puts the generation
ID, manifest digest, accounting method and cache scope under `data`. The v1
advisor report is in `data.report`. The command takes a read-only pin, verifies
the selected inventory, and checks the selection again before reporting. It
never loads models, refreshes the release cache, repairs an index, collects old
generations or executes a recommendation.

| Domain | What counts |
|---|---|
| `vector_index` | Vector files under `vector/`, excluding the index manifest and repair files. A lexical-only generation can have zero vector bytes. |
| `lexical_index` | Files under `lexical/`, excluding its index manifest and repair files. |
| `metadata` | Both index manifests, the sentinel, catalog and remaining sealed metadata. |
| `artifact` | The bundle inventory itself, the reuse receipt and `.fec` repair files. |
| `model_cache` | Regular files in the configured model directory, including models shared with other stores. |

Bytes are logical file lengths. Unix counts a shared inode once, charging the
bundle inventory first, then sealed paths in sorted order, then the cache.
Other platforms count each path. A link shared with an older generation still
contributes its full length here. File lengths give no reliable estimate of
fragmentation or reclaimable space, so the live report credits zero savings.
The configured store budget also covers retained generations and excludes the
cache, so the selected report leaves `budget_bytes` unset. Dominant domains can
still trigger the policy's oversized classification. For whole-store usage,
include inactive generations, activation history, query caches and other files
outside the selected bundle separately.

An empty cache directory measures zero. A missing cache, a cache overlapping
the store, links or special files in the cache, invalid or incomplete selection,
accounting overflow and a different final selection all cause a nonzero exit.
Hard links are supported. Cache files are sampled during the walk. Pause model
installations if you need comparable repeat measurements.

The replay command inside each recommendation exercises the policy fixture for
that scenario. To repeat the live measurement, rerun the status command above
and compare generation ID and manifest digest.

## Policy and fixtures

The v1 policy covers the following behavior.

- dry-run-only reports with `automatic_deletion_allowed: false`
- required coverage for all five footprint domains
- deterministic threshold policy for small, fragmented, and oversized index states
- projected byte savings on every recommendation
- explicit risk labels for low, medium, and high impact operator choices
- exact replay commands for each domain recommendation

### Contract files

- `schemas/fsfs-index-footprint-advisor-v1.schema.json`
- `schemas/fixtures/fsfs-index-footprint-advisor-contract-v1.json`
- `schemas/fixtures/fsfs-index-footprint-advisor-small-v1.json`
- `schemas/fixtures/fsfs-index-footprint-advisor-fragmented-v1.json`
- `schemas/fixtures/fsfs-index-footprint-advisor-oversized-v1.json`
- `schemas/fixtures-invalid/fsfs-index-footprint-advisor-invalid-auto-delete-v1.json`
- `schemas/fixtures-invalid/fsfs-index-footprint-advisor-invalid-missing-replay-v1.json`

To replay one policy fixture, run

```bash
FSFS_INDEX_FOOTPRINT_FIXTURE=fragmented FSFS_INDEX_FOOTPRINT_DOMAIN=vector_index cargo test -p frankensearch-fsfs index_footprint_advisor_policy_suite -- --nocapture
```

To validate schema fixtures and the focused Rust suite, run

```bash
scripts/check_fsfs_index_footprint_advisor.sh --mode all
```
