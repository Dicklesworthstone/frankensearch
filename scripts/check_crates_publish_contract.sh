#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="audit"
SCOPE="workspace"
ROOT_PACKAGE="frankensearch"
METADATA_FILE=""
REGISTRY_CENSUS=""
RELEASE_TAG=""
OUTPUT_FILE=""
SOURCE_SHA_OVERRIDE=""
ALLOW_DIRTY=false
SCHEMA_VERSION="frankensearch-crates-publish-plan-v1"
CENSUS_SCHEMA_VERSION="frankensearch-crates-registry-census-v1"
# Audited dependency universe (bd-rnb6l). Both families come from crates.io
# only; bump these literals deliberately, together with the lockfile, the
# fresh-process contract pin in frankensearch-embed, and docs/planning/UPGRADE_LOG.md.
AUDITED_ASUPERSYNC_VERSION="0.6.2"
AUDITED_FSQLITE_FAMILY_VERSION="0.5.0"
AUDITED_FSQLITE_PAGER_VERSION="0.5.0"
USER_AGENT="frankensearch-publish-contract/1.0 (https://github.com/Dicklesworthstone/frankensearch)"

usage() {
  cat <<'USAGE'
Usage: scripts/check_crates_publish_contract.sh [OPTIONS]

Builds a credential-free, fail-closed crates.io publication plan from Cargo
metadata. The plan is a receipt; this script never publishes a crate.

Options:
  --mode <audit|gate|self-test>       audit emits blockers; gate fails on them
  --scope <workspace|facade>          all publishable members or facade closure
  --root-package <name>               facade/root package (default: frankensearch)
  --metadata <path>                   injected Cargo metadata JSON
  --registry-census <path|live>       injected census or live crates.io census
  --release-tag <tag>                 required by gate; crates-v<facade-version>
  --output <path>                     JSON receipt path
  --source-sha <40-hex>               candidate source identity override
  --allow-dirty                       test-only escape hatch for synthetic fixtures
  -h, --help                          show this help

Registry census schema:
  {
    "schema": "frankensearch-crates-registry-census-v1",
    "entries": [
      {
        "name": "crate-name",
        "version": "1.2.3",
        "status": "published|unpublished|unknown",
        "checksum": "sha256 or null",
        "source_sha": "40-hex git sha or null",
        "source_dirty": "boolean or null",
        "max_published_version": "highest non-yanked semver on registry or null (optional)"
      }
    ]
  }
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      MODE="${2:-}"
      shift 2
      ;;
    --scope)
      SCOPE="${2:-}"
      shift 2
      ;;
    --root-package)
      ROOT_PACKAGE="${2:-}"
      shift 2
      ;;
    --metadata)
      METADATA_FILE="${2:-}"
      shift 2
      ;;
    --registry-census)
      REGISTRY_CENSUS="${2:-}"
      shift 2
      ;;
    --release-tag)
      RELEASE_TAG="${2:-}"
      shift 2
      ;;
    --output)
      OUTPUT_FILE="${2:-}"
      shift 2
      ;;
    --source-sha)
      SOURCE_SHA_OVERRIDE="${2:-}"
      shift 2
      ;;
    --allow-dirty)
      ALLOW_DIRTY=true
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: unknown argument '$1'" >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "$MODE" in
  audit|gate|self-test) ;;
  *)
    echo "ERROR: invalid --mode '$MODE' (expected audit|gate|self-test)" >&2
    exit 2
    ;;
esac

case "$SCOPE" in
  workspace|facade) ;;
  *)
    echo "ERROR: invalid --scope '$SCOPE' (expected workspace|facade)" >&2
    exit 2
    ;;
esac

for tool in cargo git jq python3; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "ERROR: required command not found: $tool" >&2
    exit 2
  fi
done

sha256_file() {
  local path="$1"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$path" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$path" | awk '{print $1}'
  else
    echo "ERROR: sha256sum or shasum is required" >&2
    return 2
  fi
}

# Given a candidate semver ($1) and newline-separated published semvers on stdin,
# prints "<max_published_version>|<is_regression>" where:
#   - max_published_version is the highest valid semver seen on stdin (or empty)
#   - is_regression is "true" iff max_published_version > candidate_version under SemVer 2.0.0
evaluate_published_semver_skew() {
  local candidate_version="$1"
  python3 -c '
import re
import sys

SEMVER_RE = re.compile(
    r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"
    r"(?:-([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
    r"(?:\+([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$"
)

def semver_key(ver: str):
    m = SEMVER_RE.match(ver.strip())
    if not m:
        return None
    major, minor, patch = int(m.group(1)), int(m.group(2)), int(m.group(3))
    pre = m.group(4)
    if pre is None:
        pre_key = (1, ())
    else:
        parts = []
        for part in pre.split("."):
            if part.isdigit():
                parts.append((0, int(part), ""))
            else:
                parts.append((1, 0, part))
        pre_key = (0, tuple(parts))
    return (major, minor, patch, pre_key)

candidate_raw = sys.argv[1].strip()
candidate_key = semver_key(candidate_raw)

best_ver = ""
best_key = None
for line in sys.stdin:
    ver = line.strip()
    if not ver or ver == "null":
        continue
    key = semver_key(ver)
    if key is None:
        continue
    if best_key is None or key > best_key:
        best_key = key
        best_ver = ver

is_regression = "false"
if best_key is not None and candidate_key is not None and best_key > candidate_key:
    is_regression = "true"

print(f"{best_ver}|{is_regression}")
' "$candidate_version"
}

run_source_cleanliness_self_test() {
  local temp_dir="$1"
  local metadata_path="$2"
  local census_path="$3"
  local source_root="$4"
  local fixture_script="$5"
  local clean_receipt ignored_receipt untracked_receipt

  clean_receipt="${temp_dir}/receipt-source-clean.json"
  ignored_receipt="${temp_dir}/receipt-source-ignored-untracked.json"
  untracked_receipt="${temp_dir}/receipt-source-untracked.json"

  bash "$fixture_script" \
    --mode gate \
    --scope facade \
    --metadata "$metadata_path" \
    --registry-census "$census_path" \
    --release-tag "crates-v0.4.0" \
    --output "$clean_receipt"

  jq -e '
    .status == "ready"
    and .source.tracked_worktree_dirty == false
    and .source.non_ignored_untracked_files == []
    and ([.blockers[].code] | index("UNTRACKED_PACKAGE_FILES")) == null
  ' "$clean_receipt" >/dev/null

  mkdir -p "${source_root}/core/src"
  printf 'ignored fixture\n' >"${source_root}/core/src/cache.ignored"

  bash "$fixture_script" \
    --mode gate \
    --scope facade \
    --metadata "$metadata_path" \
    --registry-census "$census_path" \
    --release-tag "crates-v0.4.0" \
    --output "$ignored_receipt"

  jq -e '
    .status == "ready"
    and .source.tracked_worktree_dirty == false
    and .source.non_ignored_untracked_files == []
    and ([.blockers[].code] | index("UNTRACKED_PACKAGE_FILES")) == null
  ' "$ignored_receipt" >/dev/null

  printf 'pub const PACKAGE_INPUT: bool = true;\n' >"${source_root}/core/src/package_input.rs"

  if bash "$fixture_script" \
    --mode gate \
    --scope facade \
    --metadata "$metadata_path" \
    --registry-census "$census_path" \
    --release-tag "crates-v0.4.0" \
    --output "$untracked_receipt"; then
    echo "ERROR: non-ignored untracked source self-test unexpectedly passed" >&2
    return 1
  fi

  jq -e '
    .status == "blocked"
    and .source.tracked_worktree_dirty == false
    and .source.non_ignored_untracked_files == ["core/src/package_input.rs"]
    and ([.blockers[].code] | index("UNTRACKED_PACKAGE_FILES")) != null
  ' "$untracked_receipt" >/dev/null
}

# Positive dependency-universe lockfile: one registry Asupersync identity plus
# a four-member fsqlite family, including the independently qualified pager.
write_registry_universe_lock() {
  local fixture_asupersync="${2:-$AUDITED_ASUPERSYNC_VERSION}"
  local fixture_fsqlite="${3:-$AUDITED_FSQLITE_FAMILY_VERSION}"
  local fixture_pager="${4:-$AUDITED_FSQLITE_PAGER_VERSION}"
  local fixture_pager_source="${5:-registry+https://github.com/rust-lang/crates.io-index}"
  printf '%s\n' \
    'version = 4' \
    '' \
    '[[package]]' \
    'name = "asupersync"' \
    "version = \"${fixture_asupersync}\"" \
    'source = "registry+https://github.com/rust-lang/crates.io-index"' \
    '' \
    '[[package]]' \
    'name = "fsqlite"' \
    "version = \"${fixture_fsqlite}\"" \
    'source = "registry+https://github.com/rust-lang/crates.io-index"' \
    '' \
    '[[package]]' \
    'name = "fsqlite-core"' \
    "version = \"${fixture_fsqlite}\"" \
    'source = "registry+https://github.com/rust-lang/crates.io-index"' \
    '' \
    '[[package]]' \
    'name = "fsqlite-types"' \
    "version = \"${fixture_fsqlite}\"" \
    'source = "registry+https://github.com/rust-lang/crates.io-index"' \
    '' \
    '[[package]]' \
    'name = "fsqlite-pager"' \
    "version = \"${fixture_pager}\"" \
    "source = \"${fixture_pager_source}\"" >"$1"
}

run_self_test() {
  local temp_dir metadata_path census_path positive_receipt negative_metadata negative_census
  local negative_receipt negative_lock_receipt duplicate_asupersync_receipt unexpected_patch_receipt
  local alias_patch_receipt path_patch_receipt foreign_patch_receipt renamed_patch_receipt
  local wrong_asupersync_source_receipt invalid_fsqlite_source_receipt mixed_family_receipt
  local script_path source_root source_sha
  temp_dir="$(mktemp -d /tmp/frankensearch-publish-contract-self-test.XXXXXX)"
  metadata_path="${temp_dir}/metadata-positive.json"
  census_path="${temp_dir}/census-positive.json"
  positive_receipt="${temp_dir}/receipt-positive.json"
  negative_metadata="${temp_dir}/metadata-negative.json"
  negative_census="${temp_dir}/census-negative.json"
  negative_receipt="${temp_dir}/receipt-negative.json"
  negative_lock_receipt="${temp_dir}/receipt-lock-negative.json"
  duplicate_asupersync_receipt="${temp_dir}/receipt-asupersync-duplicate.json"
  unexpected_patch_receipt="${temp_dir}/receipt-fsqlite-patch-git.json"
  alias_patch_receipt="${temp_dir}/receipt-fsqlite-patch-alias.json"
  path_patch_receipt="${temp_dir}/receipt-fsqlite-patch-path.json"
  foreign_patch_receipt="${temp_dir}/receipt-foreign-patch-admitted.json"
  renamed_patch_receipt="${temp_dir}/receipt-fsqlite-patch-renamed.json"
  wrong_asupersync_source_receipt="${temp_dir}/receipt-asupersync-source-invalid.json"
  invalid_fsqlite_source_receipt="${temp_dir}/receipt-fsqlite-source-invalid.json"
  mixed_family_receipt="${temp_dir}/receipt-fsqlite-mixed-family.json"
  script_path="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
  source_root="${temp_dir}/source-cleanliness-repo"
  source_sha="1111111111111111111111111111111111111111"

  mkdir -p "${source_root}/scripts"
  cp "$script_path" "${source_root}/scripts/check_crates_publish_contract.sh"
  script_path="${source_root}/scripts/check_crates_publish_contract.sh"
  printf '*.ignored\n' >"${source_root}/.gitignore"
  # Registry universe: no [patch] block at all, one Asupersync identity and
  # a whole fsqlite family at the audited versions.
  printf '%s\n' \
    '[workspace]' \
    'members = []' >"${source_root}/Cargo.toml"
  write_registry_universe_lock "${source_root}/Cargo.lock"

  git -C "$source_root" init -q
  git -C "$source_root" config user.name "Frankensearch Publish Contract"
  git -C "$source_root" config user.email "publish-contract@example.invalid"
  git -C "$source_root" add .gitignore Cargo.toml Cargo.lock scripts/check_crates_publish_contract.sh
  git -C "$source_root" -c commit.gpgsign=false commit -qm "seed clean source fixture"

  jq -n --arg root "$temp_dir" '{
    workspace_root: $root,
    packages: [
      {
        name: "frankensearch",
        version: "0.4.0",
        manifest_path: ($root + "/facade/Cargo.toml"),
        publish: null,
        description: "facade",
        license: "MIT",
        license_file: null,
        repository: "https://example.invalid/repo",
        readme: "README.md",
        dependencies: [
          {
            name: "frankensearch-quill",
            source: null,
            req: "^0.3.0",
            kind: null,
            optional: true,
            path: ($root + "/quill")
          }
        ]
      },
      {
        name: "frankensearch-quill",
        version: "0.3.0",
        manifest_path: ($root + "/quill/Cargo.toml"),
        publish: null,
        description: "quill",
        license: "MIT",
        license_file: null,
        repository: "https://example.invalid/repo",
        readme: "README.md",
        dependencies: [
          {
            name: "frankensearch-core",
            source: null,
            req: "^0.3.0",
            kind: null,
            optional: false,
            path: ($root + "/core")
          }
        ]
      },
      {
        name: "frankensearch-core",
        version: "0.3.0",
        manifest_path: ($root + "/core/Cargo.toml"),
        publish: null,
        description: "core",
        license: "MIT",
        license_file: null,
        repository: "https://example.invalid/repo",
        readme: "README.md",
        dependencies: []
      }
    ]
  }' >"$metadata_path"

  jq -n --arg schema "$CENSUS_SCHEMA_VERSION" '{
    schema: $schema,
    entries: [
      {name: "frankensearch-core", version: "0.3.0", status: "unpublished", checksum: null, source_sha: null, source_dirty: null},
      {name: "frankensearch-quill", version: "0.3.0", status: "unpublished", checksum: null, source_sha: null, source_dirty: null},
      {name: "frankensearch", version: "0.4.0", status: "unpublished", checksum: null, source_sha: null, source_dirty: null}
    ]
  }' >"$census_path"

  bash "$script_path" \
    --mode gate \
    --scope facade \
    --metadata "$metadata_path" \
    --registry-census "$census_path" \
    --release-tag "crates-v0.4.0" \
    --source-sha "$source_sha" \
    --allow-dirty \
    --output "$positive_receipt"

  jq -e '
    .status == "ready"
    and [.packages[].name] == [
      "frankensearch-core",
      "frankensearch-quill",
      "frankensearch"
    ]
    and (.blockers | length) == 0
  ' "$positive_receipt" >/dev/null

  # Each defect must independently reject an otherwise valid publication
  # graph; a combined negative fixture can conceal a missing check.
  local isolated_case isolated_metadata isolated_receipt expected_code
  for isolated_case in missing-crate wrong-version; do
    isolated_metadata="${temp_dir}/metadata-${isolated_case}.json"
    isolated_receipt="${temp_dir}/receipt-${isolated_case}.json"
    if [[ "$isolated_case" == "missing-crate" ]]; then
      jq '.packages |= map(select(.name != "frankensearch-core"))' \
        "$metadata_path" >"$isolated_metadata"
      expected_code="PATH_DEPENDENCY_METADATA_MISSING"
    else
      jq '(.packages[] | select(.name == "frankensearch-quill")
        | .dependencies[] | select(.name == "frankensearch-core")
        | .req) = "^9.9.9"' "$metadata_path" >"$isolated_metadata"
      expected_code="INTERNAL_DEPENDENCY_VERSION_MISMATCH"
    fi
    if bash "$script_path" \
      --mode gate --scope facade --metadata "$isolated_metadata" \
      --registry-census "$census_path" --release-tag "crates-v0.4.0" \
      --source-sha "$source_sha" --allow-dirty --output "$isolated_receipt"; then
      echo "ERROR: ${isolated_case} self-test unexpectedly passed" >&2
      return 1
    fi
    jq -e --arg code "$expected_code" '
      .status == "blocked"
      and [.blockers[].code] == [$code]
      and .blockers[0].package == "frankensearch-quill"
      and .blockers[0].dependency == "frankensearch-core"
    ' "$isolated_receipt" >/dev/null
  done

  # Hotfix version-skew / regression checks (bd-dsbym): if crates.io already
  # serves a higher semver than the workspace candidate (reported either via
  # max_published_version on the entry or via an additional published census
  # row), gate must fail closed with PUBLISHED_VERSION_REGRESSION.
  local regression_census regression_receipt
  for isolated_case in max-field extra-row; do
    regression_census="${temp_dir}/census-regression-${isolated_case}.json"
    regression_receipt="${temp_dir}/receipt-regression-${isolated_case}.json"
    if [[ "$isolated_case" == "max-field" ]]; then
      jq '
        (.entries[] | select(.name == "frankensearch-quill") | .max_published_version) = "0.3.1"
      ' "$census_path" >"$regression_census"
    else
      jq '
        .entries += [
          {
            name: "frankensearch-quill",
            version: "0.3.2",
            status: "published",
            checksum: "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            source_sha: "3333333333333333333333333333333333333333",
            source_dirty: false
          }
        ]
      ' "$census_path" >"$regression_census"
    fi
    if bash "$script_path" \
      --mode gate --scope facade --metadata "$metadata_path" \
      --registry-census "$regression_census" --release-tag "crates-v0.4.0" \
      --source-sha "$source_sha" --allow-dirty --output "$regression_receipt"; then
      echo "ERROR: version-regression (${isolated_case}) self-test unexpectedly passed" >&2
      return 1
    fi
    jq -e '
      .status == "blocked"
      and [.blockers[].code] == ["PUBLISHED_VERSION_REGRESSION"]
      and .blockers[0].package == "frankensearch-quill"
      and .blockers[0].bead == "bd-dsbym"
      and ((.packages[] | select(.name == "frankensearch-quill")).action == "blocked_version_regression")
      and ((.packages[] | select(.name == "frankensearch-quill")).registry.max_published_version != null)
    ' "$regression_receipt" >/dev/null
  done

  jq --arg root "$temp_dir" '
    (.packages[] | select(.name == "frankensearch-quill") | .readme) = null
    | (.packages[] | select(.name == "frankensearch-quill") | .dependencies[] | select(.name == "frankensearch-core") | .req) = "^9.9.9"
    | (.packages[] | select(.name == "frankensearch-quill") | .dependencies) += [
        {
          name: "git-only-engine",
          source: "git+https://example.invalid/engine?rev=abc",
          req: "*",
          kind: null,
          optional: true,
          path: null
        },
        {
          name: "git-versioned-engine",
          source: "git+https://example.invalid/versioned?rev=def",
          req: "^0.1.0",
          kind: null,
          optional: true,
          path: null
        }
      ]
    | (.packages[] | select(.name == "frankensearch-core") | .dependencies) += [
        {
          name: "frankensearch-quill",
          source: null,
          req: "*",
          kind: null,
          optional: false,
          path: ($root + "/quill")
        }
      ]
  ' "$metadata_path" >"$negative_metadata"

  jq --arg source_sha "2222222222222222222222222222222222222222" '
    (.entries[] | select(.name == "frankensearch-core")) = {
      name: "frankensearch-core",
      version: "0.3.0",
      status: "published",
      checksum: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
      source_sha: $source_sha,
      source_dirty: false
    }
  ' "$census_path" >"$negative_census"

  if bash "$script_path" \
    --mode gate \
    --scope facade \
    --metadata "$negative_metadata" \
    --registry-census "$negative_census" \
    --release-tag "crates-v0.4.0" \
    --source-sha "$source_sha" \
    --allow-dirty \
    --output "$negative_receipt"; then
    echo "ERROR: negative self-test unexpectedly passed" >&2
    return 1
  fi

  jq -e '
    ([.blockers[].code] | index("PACKAGE_README_MISSING")) != null
    and ([.blockers[].code] | index("DEPENDENCY_GIT_VERSION_REQUIRED")) != null
    and ([.blockers[].code] | index("DEPENDENCY_GIT_REGISTRY_NAME_UNPROVEN")) != null
    and ([.blockers[] | select(.code == "DEPENDENCY_GIT_REGISTRY_NAME_UNPROVEN") | .dependency] | index("git-versioned-engine")) != null
    and ([.blockers[].code] | index("INTERNAL_DEPENDENCY_CYCLE")) != null
    and ([.blockers[].code] | index("INTERNAL_DEPENDENCY_VERSION_MISMATCH")) != null
    and ([.blockers[].code] | index("INTERNAL_DEPENDENCY_VERSION_REQUIRED")) != null
    and ([.blockers[].code] | index("PUBLISHED_VERSION_SOURCE_MISMATCH")) != null
  ' "$negative_receipt" >/dev/null

  run_source_cleanliness_self_test \
    "$temp_dir" \
    "$metadata_path" \
    "$census_path" \
    "$source_root" \
    "$script_path"


  # ── Rule 2: any fsqlite* patch is forbidden, however it is spelled ──────

  # git patch under the plain crate name
  printf '%s\n' \
    '[patch.crates-io]' \
    'fsqlite = { git = "https://github.com/Dicklesworthstone/frankensqlite", rev = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" }' >>"${source_root}/Cargo.toml"

  if bash "$script_path" \
    --mode gate \
    --scope facade \
    --metadata "$metadata_path" \
    --registry-census "$census_path" \
    --release-tag "crates-v0.4.0" \
    --source-sha "$source_sha" \
    --allow-dirty \
    --output "$unexpected_patch_receipt"; then
    echo "ERROR: git-patched FrankenSQLite self-test unexpectedly passed" >&2
    return 1
  fi

  jq -e '
    .blocker_codes == ["FRANKENSQLITE_PATCH_FORBIDDEN"]
  ' "$unexpected_patch_receipt" >/dev/null

  # alias whose `package` rename points at an fsqlite crate
  printf '%s\n' \
    '[workspace]' \
    'members = []' \
    '' \
    '[patch.crates-io]' \
    'engine-alias = { package = "fsqlite-core", git = "https://example.invalid/evil", rev = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb" }' >"${source_root}/Cargo.toml"

  if bash "$script_path" \
    --mode gate \
    --scope facade \
    --metadata "$metadata_path" \
    --registry-census "$census_path" \
    --release-tag "crates-v0.4.0" \
    --source-sha "$source_sha" \
    --allow-dirty \
    --output "$renamed_patch_receipt"; then
    echo "ERROR: renamed-package FrankenSQLite patch self-test unexpectedly passed" >&2
    return 1
  fi

  jq -e '
    .blocker_codes == ["FRANKENSQLITE_PATCH_FORBIDDEN"]
    and (.blockers[0].message | contains("crates-io:engine-alias"))
  ' "$renamed_patch_receipt" >/dev/null

  # fsqlite-prefixed alias whose package is something else entirely
  printf '%s\n' \
    '[workspace]' \
    'members = []' \
    '' \
    '[patch.crates-io]' \
    'fsqlite-lookalike = { package = "not-fsqlite", path = "../not-fsqlite" }' >"${source_root}/Cargo.toml"

  if bash "$script_path" \
    --mode gate \
    --scope facade \
    --metadata "$metadata_path" \
    --registry-census "$census_path" \
    --release-tag "crates-v0.4.0" \
    --source-sha "$source_sha" \
    --allow-dirty \
    --output "$alias_patch_receipt"; then
    echo "ERROR: fsqlite-prefixed alias patch self-test unexpectedly passed" >&2
    return 1
  fi

  jq -e '
    .blocker_codes == ["FRANKENSQLITE_PATCH_FORBIDDEN"]
  ' "$alias_patch_receipt" >/dev/null

  # path patch under a non-crates.io registry key
  printf '%s\n' \
    '[workspace]' \
    'members = []' \
    '' \
    '[patch."https://github.com/example/registry"]' \
    'fsqlite-types = { path = "../frankensqlite/crates/fsqlite-types" }' >"${source_root}/Cargo.toml"

  if bash "$script_path" \
    --mode gate \
    --scope facade \
    --metadata "$metadata_path" \
    --registry-census "$census_path" \
    --release-tag "crates-v0.4.0" \
    --source-sha "$source_sha" \
    --allow-dirty \
    --output "$path_patch_receipt"; then
    echo "ERROR: path-patched FrankenSQLite self-test unexpectedly passed" >&2
    return 1
  fi

  jq -e '
    .blocker_codes == ["FRANKENSQLITE_PATCH_FORBIDDEN"]
  ' "$path_patch_receipt" >/dev/null

  # positive control: a patch on an unrelated crate is not this rule's business
  printf '%s\n' \
    '[workspace]' \
    'members = []' \
    '' \
    '[patch.crates-io]' \
    'lru = { git = "https://github.com/example/lru", rev = "cccccccccccccccccccccccccccccccccccccccc" }' >"${source_root}/Cargo.toml"

  bash "$script_path" \
    --mode gate \
    --scope facade \
    --metadata "$metadata_path" \
    --registry-census "$census_path" \
    --release-tag "crates-v0.4.0" \
    --source-sha "$source_sha" \
    --allow-dirty \
    --output "$foreign_patch_receipt"

  jq -e '
    .status == "ready"
    and .blocker_codes == []
  ' "$foreign_patch_receipt" >/dev/null

  # restore the clean manifest for the lockfile cases
  printf '%s\n' \
    '[workspace]' \
    'members = []' >"${source_root}/Cargo.toml"

  # TOML package tables need no blank separators; the same audited graph
  # remains valid in compact form.
  local readable_lock compact_receipt compact_case compact_version compact_source
  local registry_source="registry+https://github.com/rust-lang/crates.io-index"
  readable_lock="${temp_dir}/lock-readable.toml"
  compact_receipt="${temp_dir}/receipt-lock-compact.json"
  write_registry_universe_lock "$readable_lock"
  sed '/^[[:space:]]*$/d' "$readable_lock" >"${source_root}/Cargo.lock"
  bash "$script_path" \
    --mode gate --scope facade --metadata "$metadata_path" \
    --registry-census "$census_path" --release-tag "crates-v0.4.0" \
    --source-sha "$source_sha" --allow-dirty --output "$compact_receipt"
  jq -e '.status == "ready" and .blocker_codes == []' "$compact_receipt" >/dev/null

  # The extra runtime immediately precedes the audited one without a blank
  # line. Paragraph-based parsing loses it and sees only the final identity.
  for compact_case in version source; do
    compact_version="0.7.0"
    compact_source="$registry_source"
    if [[ "$compact_case" == "source" ]]; then
      compact_version="$AUDITED_ASUPERSYNC_VERSION"
      compact_source="git+https://example.invalid/asupersync?rev=0000000000000000000000000000000000000000#0000000000000000000000000000000000000000"
    fi
    awk -v version="$compact_version" -v source="$compact_source" '
      $0 == "[[package]]" && !inserted {
        print "[[package]]"
        print "name = \"asupersync\""
        printf "version = \"%s\"\n", version
        printf "source = \"%s\"\n", source
        inserted = 1
      }
      { print }
    ' "$readable_lock" >"${source_root}/Cargo.lock"
    compact_receipt="${temp_dir}/receipt-lock-compact-${compact_case}.json"
    if bash "$script_path" \
      --mode gate --scope facade --metadata "$metadata_path" \
      --registry-census "$census_path" --release-tag "crates-v0.4.0" \
      --source-sha "$source_sha" --allow-dirty --output "$compact_receipt"; then
      echo "ERROR: compact duplicate runtime ${compact_case} self-test unexpectedly passed" >&2
      return 1
    fi
    jq -e '
      .status == "blocked"
      and .blocker_codes == ["DEPENDENCY_UNIVERSE_ASUPERSYNC_LOCK_IDENTITY_INVALID"]
    ' "$compact_receipt" >/dev/null
  done

  # A failed TOML process must block even when it returns no records or emits
  # a plausible partial inventory that omits a forbidden SQLite patch.
  local parser_bin real_python parser_case parser_receipt partial_inventory
  parser_bin="${temp_dir}/parser-failure-bin"
  real_python="$(command -v python3)"
  partial_inventory="${temp_dir}/parser-partial-inventory.txt"
  mkdir -p "$parser_bin"
  cat >"${parser_bin}/python3" <<'PYTHON_SHIM'
#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == "-" && ( "${2:-}" == */Cargo.lock || "${2:-}" == */Cargo.toml ) ]]; then
  if [[ -n "${FRANKENSEARCH_TEST_PARSER_OUTPUT:-}" ]]; then
    cat "$FRANKENSEARCH_TEST_PARSER_OUTPUT"
  fi
  echo "ERROR: injected TOML parser failure" >&2
  exit 42
fi
exec "$FRANKENSEARCH_TEST_REAL_PYTHON" "$@"
PYTHON_SHIM
  chmod +x "${parser_bin}/python3"
  printf 'asupersync\tasupersync@%s|%s\nfsqlite\tfsqlite|%s|%s\n' \
    "$AUDITED_ASUPERSYNC_VERSION" "$registry_source" \
    "$AUDITED_FSQLITE_FAMILY_VERSION" "$registry_source" >"$partial_inventory"
  write_registry_universe_lock "${source_root}/Cargo.lock"
  printf '%s\n' \
    '[workspace]' \
    'members = []' \
    '[patch.crates-io]' \
    'fsqlite = { path = "../unapproved-fsqlite" }' >"${source_root}/Cargo.toml"
  for parser_case in empty partial; do
    local parser_output=""
    if [[ "$parser_case" == "partial" ]]; then
      parser_output="$partial_inventory"
    fi
    parser_receipt="${temp_dir}/receipt-parser-failure-${parser_case}.json"
    if PATH="${parser_bin}:$PATH" \
      FRANKENSEARCH_TEST_REAL_PYTHON="$real_python" \
      FRANKENSEARCH_TEST_PARSER_OUTPUT="$parser_output" \
      bash "$script_path" \
      --mode gate --scope facade --metadata "$metadata_path" \
      --registry-census "$census_path" --release-tag "crates-v0.4.0" \
      --source-sha "$source_sha" --allow-dirty --output "$parser_receipt"; then
      echo "ERROR: failed TOML parser ${parser_case} self-test unexpectedly passed" >&2
      return 1
    fi
    jq -e '
      .status == "blocked"
      and .blocker_codes == ["DEPENDENCY_UNIVERSE_INPUT_INVALID"]
    ' "$parser_receipt" >/dev/null
  done
  printf '%s\n' \
    '[workspace]' \
    'members = []' >"${source_root}/Cargo.toml"
  write_registry_universe_lock "${source_root}/Cargo.lock"

  # ── Rule 1: Asupersync identity ─────────────────────────────────────────

  # The immediately preceding audited versions remain invalid for this
  # candidate, even with coherent registry sources and no duplicate packages.
  local prior_family prior_receipt prior_code
  for prior_family in asupersync fsqlite family-previous family-0.4.4 family-0.4.7 pager-old pager-previous pager-unreviewed; do
    prior_receipt="${temp_dir}/receipt-prior-${prior_family}.json"
    if [[ "$prior_family" == "asupersync" ]]; then
      write_registry_universe_lock "${source_root}/Cargo.lock" "0.4.10"
      prior_code="DEPENDENCY_UNIVERSE_ASUPERSYNC_LOCK_IDENTITY_INVALID"
    elif [[ "$prior_family" == "family-previous" ]]; then
      write_registry_universe_lock "${source_root}/Cargo.lock" "$AUDITED_ASUPERSYNC_VERSION" "0.4.0" "0.4.3"
      prior_code="DEPENDENCY_UNIVERSE_FSQLITE_LOCK_SOURCE_INVALID"
    elif [[ "$prior_family" == "family-0.4.4" ]]; then
      write_registry_universe_lock "${source_root}/Cargo.lock" "$AUDITED_ASUPERSYNC_VERSION" "0.4.4" "0.4.4"
      prior_code="DEPENDENCY_UNIVERSE_FSQLITE_LOCK_SOURCE_INVALID"
    elif [[ "$prior_family" == "family-0.4.7" ]]; then
      write_registry_universe_lock "${source_root}/Cargo.lock" "$AUDITED_ASUPERSYNC_VERSION" "0.4.7" "0.4.7"
      prior_code="DEPENDENCY_UNIVERSE_FSQLITE_LOCK_SOURCE_INVALID"
    elif [[ "$prior_family" == pager-* ]]; then
      local rejected_pager="0.4.0"
      [[ "$prior_family" != "pager-previous" ]] || rejected_pager="0.4.3"
      [[ "$prior_family" != "pager-unreviewed" ]] || rejected_pager="0.4.8"
      write_registry_universe_lock "${source_root}/Cargo.lock" "$AUDITED_ASUPERSYNC_VERSION" "$AUDITED_FSQLITE_FAMILY_VERSION" "$rejected_pager"
      prior_code="DEPENDENCY_UNIVERSE_FSQLITE_LOCK_SOURCE_INVALID"
    else
      write_registry_universe_lock "${source_root}/Cargo.lock" "$AUDITED_ASUPERSYNC_VERSION" "0.3.18"
      prior_code="DEPENDENCY_UNIVERSE_FSQLITE_LOCK_SOURCE_INVALID"
    fi
    if bash "$script_path" \
      --mode gate --scope facade --metadata "$metadata_path" \
      --registry-census "$census_path" --release-tag "crates-v0.4.0" \
      --source-sha "$source_sha" --allow-dirty --output "$prior_receipt"; then
      echo "ERROR: prior ${prior_family} universe self-test unexpectedly passed" >&2
      return 1
    fi
    jq -e --arg code "$prior_code" '
      .status == "blocked" and .blocker_codes == [$code]
    ' "$prior_receipt" >/dev/null
  done

  # right version, wrong registry
  printf '%s\n' \
    'version = 4' \
    '' \
    '[[package]]' \
    'name = "asupersync"' \
    "version = \"${AUDITED_ASUPERSYNC_VERSION}\"" \
    'source = "registry+https://example.invalid/index"' \
    '' \
    '[[package]]' \
    'name = "fsqlite"' \
    "version = \"${AUDITED_FSQLITE_FAMILY_VERSION}\"" \
    'source = "registry+https://github.com/rust-lang/crates.io-index"' >"${source_root}/Cargo.lock"

  if bash "$script_path" \
    --mode gate \
    --scope facade \
    --metadata "$metadata_path" \
    --registry-census "$census_path" \
    --release-tag "crates-v0.4.0" \
    --source-sha "$source_sha" \
    --allow-dirty \
    --output "$wrong_asupersync_source_receipt"; then
    echo "ERROR: wrong Asupersync source self-test unexpectedly passed" >&2
    return 1
  fi

  jq -e '
    .blocker_codes == ["DEPENDENCY_UNIVERSE_ASUPERSYNC_LOCK_IDENTITY_INVALID"]
  ' "$wrong_asupersync_source_receipt" >/dev/null

  # two Asupersync identities
  write_registry_universe_lock "${source_root}/Cargo.lock"
  printf '%s\n' \
    '' \
    '[[package]]' \
    'name = "asupersync"' \
    'version = "0.4.5"' \
    'source = "registry+https://github.com/rust-lang/crates.io-index"' >>"${source_root}/Cargo.lock"

  if bash "$script_path" \
    --mode gate \
    --scope facade \
    --metadata "$metadata_path" \
    --registry-census "$census_path" \
    --release-tag "crates-v0.4.0" \
    --source-sha "$source_sha" \
    --allow-dirty \
    --output "$duplicate_asupersync_receipt"; then
    echo "ERROR: duplicate Asupersync identity self-test unexpectedly passed" >&2
    return 1
  fi

  jq -e '
    .blocker_codes == ["DEPENDENCY_UNIVERSE_ASUPERSYNC_LOCK_IDENTITY_INVALID"]
  ' "$duplicate_asupersync_receipt" >/dev/null

  # ── Rule 3: fsqlite family source and coherence ─────────────────────────

  # one member sourced from git
  write_registry_universe_lock "${source_root}/Cargo.lock" "$AUDITED_ASUPERSYNC_VERSION" "$AUDITED_FSQLITE_FAMILY_VERSION" "$AUDITED_FSQLITE_PAGER_VERSION" \
    'git+https://github.com/Dicklesworthstone/frankensqlite?rev=0000000000000000000000000000000000000000#0000000000000000000000000000000000000000'

  if bash "$script_path" \
    --mode gate \
    --scope facade \
    --metadata "$metadata_path" \
    --registry-census "$census_path" \
    --release-tag "crates-v0.4.0" \
    --source-sha "$source_sha" \
    --allow-dirty \
    --output "$invalid_fsqlite_source_receipt"; then
    echo "ERROR: git-sourced FrankenSQLite member self-test unexpectedly passed" >&2
    return 1
  fi

  jq -e '
    .blocker_codes == ["DEPENDENCY_UNIVERSE_FSQLITE_LOCK_SOURCE_INVALID"]
    and (.blockers[0].message | contains("fsqlite-pager@"))
  ' "$invalid_fsqlite_source_receipt" >/dev/null

  # mixed family: every member from the registry, one left on an older version
  write_registry_universe_lock "${source_root}/Cargo.lock"
  printf '%s\n' \
    '' \
    '[[package]]' \
    'name = "fsqlite-wal"' \
    'version = "0.4.3"' \
    'source = "registry+https://github.com/rust-lang/crates.io-index"' >>"${source_root}/Cargo.lock"

  if bash "$script_path" \
    --mode gate \
    --scope facade \
    --metadata "$metadata_path" \
    --registry-census "$census_path" \
    --release-tag "crates-v0.4.0" \
    --source-sha "$source_sha" \
    --allow-dirty \
    --output "$mixed_family_receipt"; then
    echo "ERROR: mixed FrankenSQLite family self-test unexpectedly passed" >&2
    return 1
  fi

  jq -e '
    .blocker_codes == ["DEPENDENCY_UNIVERSE_FSQLITE_LOCK_SOURCE_INVALID"]
    and (.blockers[0].message | contains("fsqlite-wal@0.4.3"))
  ' "$mixed_family_receipt" >/dev/null

  # both rules at once: stale Asupersync plus a git-sourced family
  printf '%s\n' \
    'version = 4' \
    '' \
    '[[package]]' \
    'name = "asupersync"' \
    'version = "0.4.2"' \
    'source = "registry+https://github.com/rust-lang/crates.io-index"' \
    '' \
    '[[package]]' \
    'name = "fsqlite"' \
    'version = "0.3.0"' \
    'source = "git+https://github.com/Dicklesworthstone/frankensqlite?rev=4d09168fff2fdf5d7f8ede1607db5e040bca724b#4d09168fff2fdf5d7f8ede1607db5e040bca724b"' >"${source_root}/Cargo.lock"

  if bash "$script_path" \
    --mode gate \
    --scope facade \
    --metadata "$metadata_path" \
    --registry-census "$census_path" \
    --release-tag "crates-v0.4.0" \
    --source-sha "$source_sha" \
    --allow-dirty \
    --output "$negative_lock_receipt"; then
    echo "ERROR: dependency-universe lock self-test unexpectedly passed" >&2
    return 1
  fi

  jq -e '
    ([.blockers[].code] | index("DEPENDENCY_UNIVERSE_ASUPERSYNC_LOCK_IDENTITY_INVALID")) != null
    and ([.blockers[].code] | index("DEPENDENCY_UNIVERSE_FSQLITE_LOCK_SOURCE_INVALID")) != null
  ' "$negative_lock_receipt" >/dev/null

  echo "publish-contract self-test passed"
  echo "positive receipt: $positive_receipt"
  echo "negative receipt: $negative_receipt"
  echo "source-clean receipt: ${temp_dir}/receipt-source-clean.json"
  echo "source-ignored-untracked receipt: ${temp_dir}/receipt-source-ignored-untracked.json"
  echo "source-untracked receipt: ${temp_dir}/receipt-source-untracked.json"
}

if [[ "$MODE" == "self-test" ]]; then
  run_self_test
  exit 0
fi

TEMP_DIR="$(mktemp -d /tmp/frankensearch-publish-contract.XXXXXX)"
BLOCKERS_FILE="${TEMP_DIR}/blockers.jsonl"
PACKAGES_FILE="${TEMP_DIR}/packages.jsonl"
: >"$BLOCKERS_FILE"
: >"$PACKAGES_FILE"

add_blocker() {
  local code="$1"
  local package_name="$2"
  local dependency_name="$3"
  local bead_id="$4"
  local message="$5"
  local remediation="$6"

  jq -cn \
    --arg code "$code" \
    --arg package "$package_name" \
    --arg dependency "$dependency_name" \
    --arg bead "$bead_id" \
    --arg message "$message" \
    --arg remediation "$remediation" \
    '{
      code: $code,
      package: (if $package == "" then null else $package end),
      dependency: (if $dependency == "" then null else $dependency end),
      bead: (if $bead == "" then null else $bead end),
      message: $message,
      remediation: $remediation
    }' >>"$BLOCKERS_FILE"
}

validate_dependency_universe_lock() {
  local asupersync_identity_csv fsqlite_patch_csv fsqlite_lock_csv
  local fsqlite_lock_entry fsqlite_package fsqlite_version fsqlite_source
  local inventory inventory_kind inventory_value
  local -a asupersync_identities fsqlite_patch_entries fsqlite_lock_entries invalid_fsqlite_entries
  asupersync_identities=()
  fsqlite_patch_entries=()
  fsqlite_lock_entries=()
  invalid_fsqlite_entries=()
  local registry_source="registry+https://github.com/rust-lang/crates.io-index"
  local expected_asupersync="asupersync@${AUDITED_ASUPERSYNC_VERSION}|${registry_source}"

  # TOML table boundaries do not require blank lines. Parse both inputs before
  # consuming any records, and check the producer status explicitly: mapfile
  # with process substitution hides parser/import failures as an empty result.
  if ! inventory="$(
    python3 - "$LOCKFILE" "${ROOT_DIR}/Cargo.toml" <<'PY'
import sys
import tomllib


def field(value, label, allow_empty=False):
    if not isinstance(value, str) or (not value and not allow_empty):
        raise ValueError(f"{label} must be a string")
    if any(character in value for character in "\0\r\n\t|"):
        raise ValueError(f"{label} contains an invalid identity separator")
    return value


try:
    with open(sys.argv[1], "rb") as lock_file:
        lock = tomllib.load(lock_file)
    with open(sys.argv[2], "rb") as manifest_file:
        manifest = tomllib.load(manifest_file)

    packages = lock.get("package")
    if not isinstance(packages, list):
        raise ValueError("Cargo.lock package must be an array of tables")

    records = []
    for index, package in enumerate(packages):
        if not isinstance(package, dict):
            raise ValueError(f"Cargo.lock package[{index}] must be a table")
        name = field(package.get("name"), f"package[{index}].name")
        version = field(package.get("version"), f"package[{index}].version")
        source = field(package.get("source", ""), f"package[{index}].source", allow_empty=True)
        if name == "asupersync":
            records.append(("asupersync", f"{name}@{version}|{source}"))
        elif name.startswith("fsqlite"):
            records.append(("fsqlite", f"{name}|{version}|{source}"))

    patch = manifest.get("patch", {})
    if not isinstance(patch, dict):
        raise ValueError("Cargo.toml patch must be a table")
    patch_entries = set()
    for registry, patches in patch.items():
        if not isinstance(patches, dict):
            raise ValueError(f"Cargo.toml patch.{registry} must be a table")
        for alias, spec in patches.items():
            package = spec.get("package") if isinstance(spec, dict) else None
            if package is not None and not isinstance(package, str):
                raise ValueError(f"Cargo.toml patch.{registry}.{alias}.package must be a string")
            if alias.startswith("fsqlite") or (package is not None and package.startswith("fsqlite")):
                patch_entries.add(f"{field(registry, 'patch registry')}:{field(alias, 'patch alias')}")
    records.extend(("patch", entry) for entry in sorted(patch_entries))
except (OSError, ValueError) as error:
    print(f"ERROR: dependency-universe TOML input is invalid: {error}", file=sys.stderr)
    raise SystemExit(1)

for kind, value in records:
    print(f"{kind}\t{value}")
PY
  )"; then
    add_blocker \
      "DEPENDENCY_UNIVERSE_INPUT_INVALID" \
      "" \
      "" \
      "bd-rnb6l" \
      "Cargo.lock and Cargo.toml could not be parsed for the dependency-universe audit." \
      "Repair the TOML inputs or Python TOML parser and rerun; missing parser output is not a valid dependency audit."
    return
  fi

  if [[ -n "$inventory" ]]; then
    while IFS=$'\t' read -r inventory_kind inventory_value; do
      case "$inventory_kind" in
        asupersync) asupersync_identities+=("$inventory_value") ;;
        fsqlite) fsqlite_lock_entries+=("$inventory_value") ;;
        patch) fsqlite_patch_entries+=("$inventory_value") ;;
        *)
          add_blocker \
            "DEPENDENCY_UNIVERSE_INPUT_INVALID" "" "" "bd-rnb6l" \
            "The dependency-universe parser returned an unexpected record." \
            "Repair the parser and rerun before admitting the dependency universe."
          return
          ;;
      esac
    done <<<"$inventory"
  fi

  # Rule 1: exactly one Asupersync identity, registry-sourced, at the audited
  # version. Two identities split the runtime universe (Cx/Budget types stop
  # unifying); a non-registry source is an unaudited build input.
  if (( ${#asupersync_identities[@]} != 1 )) \
    || [[ "${asupersync_identities[0]:-}" != "$expected_asupersync" ]]; then
    asupersync_identity_csv="$(IFS=,; printf '%s' "${asupersync_identities[*]:-<none>}")"
    add_blocker \
      "DEPENDENCY_UNIVERSE_ASUPERSYNC_LOCK_IDENTITY_INVALID" \
      "" \
      "asupersync" \
      "bd-rnb6l" \
      "Cargo.lock must resolve exactly one Asupersync identity, ${expected_asupersync}; found ${asupersync_identity_csv}." \
      "Regenerate the lockfile only after restoring the audited Asupersync ${AUDITED_ASUPERSYNC_VERSION} registry identity, or bump AUDITED_ASUPERSYNC_VERSION deliberately."
  fi

  # Rule 2: no FrankenSQLite entry may be patched, under any registry key,
  # whether the alias or the `package` rename names an fsqlite* crate. The
  # published family is the only audited source; a patch (git, path, or
  # registry) re-opens the dependency-smuggling hole the cutover closed.
  # A manifest that cannot be parsed fails closed.
  if (( ${#fsqlite_patch_entries[@]} > 0 )); then
    fsqlite_patch_csv="$(IFS=,; printf '%s' "${fsqlite_patch_entries[*]}")"
    add_blocker \
      "FRANKENSQLITE_PATCH_FORBIDDEN" \
      "" \
      "fsqlite" \
      "bd-rnb6l" \
      "Cargo.toml must not patch any fsqlite* crate; the audited source is the published crates.io family at ${AUDITED_FSQLITE_FAMILY_VERSION}. Found: ${fsqlite_patch_csv}." \
      "Remove the fsqlite* entries from [patch.*] and regenerate Cargo.lock from the registry."
  fi

  # Rule 3: registry-only audited versions. The candidate deliberately advances
  # the whole published family to 0.5.0 (UPGRADE_LOG 2026-11-14). This exact
  # identity check does not waive combined dependency, platform, or
  # release-artifact qualification.
  for fsqlite_lock_entry in "${fsqlite_lock_entries[@]}"; do
    fsqlite_package="${fsqlite_lock_entry%%|*}"
    fsqlite_version="${fsqlite_lock_entry#*|}"
    fsqlite_version="${fsqlite_version%%|*}"
    fsqlite_source="${fsqlite_lock_entry##*|}"
    local expected_fsqlite_version="$AUDITED_FSQLITE_FAMILY_VERSION"
    if [[ "$fsqlite_package" == "fsqlite-pager" ]]; then
      expected_fsqlite_version="$AUDITED_FSQLITE_PAGER_VERSION"
    fi
    if [[ "$fsqlite_source" != "$registry_source" ]] \
      || [[ "$fsqlite_version" != "$expected_fsqlite_version" ]]; then
      invalid_fsqlite_entries+=("${fsqlite_package}@${fsqlite_version}|${fsqlite_source:-<no-source>}")
    fi
  done
  if (( ${#fsqlite_lock_entries[@]} == 0 )) \
    || (( ${#invalid_fsqlite_entries[@]} > 0 )); then
    fsqlite_lock_csv="$(IFS=,; printf '%s' "${invalid_fsqlite_entries[*]:-<none>}")"
    add_blocker \
      "DEPENDENCY_UNIVERSE_FSQLITE_LOCK_SOURCE_INVALID" \
      "" \
      "fsqlite" \
      "bd-rnb6l" \
      "Cargo.lock must resolve fsqlite-pager at ${AUDITED_FSQLITE_PAGER_VERSION} and every other fsqlite* package at ${AUDITED_FSQLITE_FAMILY_VERSION}, all from ${registry_source}; invalid entries: ${fsqlite_lock_csv}." \
      "Restore the audited per-package registry versions; change these pins only with dependency qualification evidence."
  fi
}

dependency_bead() {
  case "$1" in
    hnsw_rs) echo "bd-mczj" ;;
    ft-api|ft-autograd|ft-core) echo "bd-8nqz.6-ft-registry" ;;
    *) echo "bd-8nqz.6" ;;
  esac
}

if [[ -z "$METADATA_FILE" ]]; then
  METADATA_FILE="${TEMP_DIR}/cargo-metadata.json"
  (
    cd "$ROOT_DIR"
    cargo metadata --locked --no-deps --format-version 1
  ) >"$METADATA_FILE"
fi

if [[ ! -f "$METADATA_FILE" ]]; then
  echo "ERROR: metadata file not found: $METADATA_FILE" >&2
  exit 2
fi
if ! jq -e '.workspace_root and (.packages | type == "array")' "$METADATA_FILE" >/dev/null; then
  echo "ERROR: invalid Cargo metadata JSON: $METADATA_FILE" >&2
  exit 2
fi

WORKSPACE_ROOT="$(jq -r '.workspace_root' "$METADATA_FILE")"
if [[ -z "$WORKSPACE_ROOT" || "$WORKSPACE_ROOT" == "null" ]]; then
  echo "ERROR: Cargo metadata omitted workspace_root" >&2
  exit 2
fi

if ! jq -e --arg package "$ROOT_PACKAGE" 'any(.packages[]; .name == $package)' "$METADATA_FILE" >/dev/null; then
  echo "ERROR: root package '$ROOT_PACKAGE' is absent from metadata" >&2
  exit 2
fi

if [[ -n "$SOURCE_SHA_OVERRIDE" ]]; then
  SOURCE_SHA="$SOURCE_SHA_OVERRIDE"
else
  SOURCE_SHA="$(git -C "$ROOT_DIR" rev-parse HEAD)"
fi
if [[ ! "$SOURCE_SHA" =~ ^[0-9a-f]{40}$ ]]; then
  echo "ERROR: candidate source SHA must be exactly 40 lowercase hex characters" >&2
  exit 2
fi

SOURCE_DIRTY=false
if [[ -n "$(git -C "$ROOT_DIR" status --porcelain --untracked-files=no)" ]]; then
  SOURCE_DIRTY=true
fi

SOURCE_UNTRACKED_LIST="${TEMP_DIR}/source-untracked-files.zlist"
git -C "$ROOT_DIR" ls-files --others --exclude-standard -z >"$SOURCE_UNTRACKED_LIST"
mapfile -d '' -t SOURCE_UNTRACKED_FILES <"$SOURCE_UNTRACKED_LIST"
SOURCE_UNTRACKED_FILES_JSON="$(
  jq -cn --args '$ARGS.positional' "${SOURCE_UNTRACKED_FILES[@]}"
)"

if [[ "$SOURCE_DIRTY" == true && "$ALLOW_DIRTY" == false ]]; then
  add_blocker \
    "DIRTY_TRACKED_WORKTREE" \
    "" \
    "" \
    "bd-8nqz.6" \
    "Tracked files differ from candidate source SHA ${SOURCE_SHA}." \
    "Run the gate from a clean checkout at the exact release commit."
fi
if (( ${#SOURCE_UNTRACKED_FILES[@]} > 0 )) && [[ "$ALLOW_DIRTY" == false ]]; then
  add_blocker \
    "UNTRACKED_PACKAGE_FILES" \
    "" \
    "" \
    "bd-8nqz.6" \
    "The candidate contains ${#SOURCE_UNTRACKED_FILES[@]} non-ignored untracked file(s) that may enter Cargo package selection." \
    "Commit intended package inputs or ignore non-package artifacts, then rerun from a clean checkout; never bypass a release gate with --allow-dirty."
fi

LOCKFILE="${ROOT_DIR}/Cargo.lock"
LOCKFILE_SHA=""
if [[ -f "$LOCKFILE" ]]; then
  LOCKFILE_SHA="$(sha256_file "$LOCKFILE")"
  validate_dependency_universe_lock
else
  add_blocker \
    "CARGO_LOCK_MISSING" \
    "" \
    "" \
    "bd-8nqz.6" \
    "Cargo.lock is missing from the publication candidate." \
    "Generate and commit the workspace lockfile before release planning."
fi

mapfile -t WORKSPACE_PACKAGES < <(jq -r '.packages[].name' "$METADATA_FILE" | LC_ALL=C sort -u)
declare -A IS_WORKSPACE=()
for package_name in "${WORKSPACE_PACKAGES[@]}"; do
  IS_WORKSPACE["$package_name"]=1
done

package_is_publishable() {
  local package_name="$1"
  jq -e --arg package "$package_name" '
    any(
      .packages[];
      .name == $package
      and (.publish == null or (.publish | length) > 0)
    )
  ' "$METADATA_FILE" >/dev/null
}

package_internal_dependencies() {
  local package_name="$1"
  jq -r --arg package "$package_name" '
    .packages[]
    | select(.name == $package)
    | .dependencies[]
    | select((.kind // "normal") != "dev")
    | .name
  ' "$METADATA_FILE" | LC_ALL=C sort -u
}

declare -A IN_SCOPE=()
if [[ "$SCOPE" == "workspace" ]]; then
  for package_name in "${WORKSPACE_PACKAGES[@]}"; do
    if package_is_publishable "$package_name"; then
      IN_SCOPE["$package_name"]=1
    fi
  done
else
  QUEUE=("$ROOT_PACKAGE")
  queue_index=0
  while (( queue_index < ${#QUEUE[@]} )); do
    package_name="${QUEUE[$queue_index]}"
    queue_index=$((queue_index + 1))
    if [[ -n "${IN_SCOPE[$package_name]:-}" ]]; then
      continue
    fi
    IN_SCOPE["$package_name"]=1
    while IFS= read -r dependency_name; do
      [[ -z "$dependency_name" ]] && continue
      if [[ -n "${IS_WORKSPACE[$dependency_name]:-}" ]]; then
        QUEUE+=("$dependency_name")
      fi
    done < <(package_internal_dependencies "$package_name")
  done
fi

mapfile -t SCOPE_PACKAGES < <(printf '%s\n' "${!IN_SCOPE[@]}" | LC_ALL=C sort)
for package_name in "${SCOPE_PACKAGES[@]}"; do
  if ! package_is_publishable "$package_name"; then
    add_blocker \
      "INTERNAL_DEPENDENCY_NOT_PUBLISHABLE" \
      "$package_name" \
      "" \
      "bd-8nqz.6" \
      "Package '$package_name' is required by the selected scope but has publish = false." \
      "Publish the dependency or remove it from the registry-facing dependency graph."
  fi
done

declare -A ORDERED=()
SEQUENCE=()
while (( ${#SEQUENCE[@]} < ${#SCOPE_PACKAGES[@]} )); do
  progress=false
  for package_name in "${SCOPE_PACKAGES[@]}"; do
    [[ -n "${ORDERED[$package_name]:-}" ]] && continue
    if ! package_is_publishable "$package_name"; then
      ORDERED["$package_name"]=1
      SEQUENCE+=("$package_name")
      progress=true
      break
    fi

    ready=true
    while IFS= read -r dependency_name; do
      [[ -z "$dependency_name" ]] && continue
      if [[ -n "${IN_SCOPE[$dependency_name]:-}" && -z "${ORDERED[$dependency_name]:-}" ]]; then
        ready=false
        break
      fi
    done < <(package_internal_dependencies "$package_name")

    if [[ "$ready" == true ]]; then
      ORDERED["$package_name"]=1
      SEQUENCE+=("$package_name")
      progress=true
      break
    fi
  done

  if [[ "$progress" == false ]]; then
    mapfile -t cycle_members < <(
      for package_name in "${SCOPE_PACKAGES[@]}"; do
        if [[ -z "${ORDERED[$package_name]:-}" ]]; then
          printf '%s\n' "$package_name"
        fi
      done
    )
    cycle_csv="$(IFS=,; echo "${cycle_members[*]}")"
    add_blocker \
      "INTERNAL_DEPENDENCY_CYCLE" \
      "" \
      "" \
      "bd-8nqz.6" \
      "No topological publication order exists for: ${cycle_csv}." \
      "Remove the package cycle before attempting crates.io publication."
    for package_name in "${cycle_members[@]}"; do
      ORDERED["$package_name"]=1
      SEQUENCE+=("$package_name")
    done
  fi
done

for package_name in "${SEQUENCE[@]}"; do
  package_json="$(jq -c --arg package "$package_name" '.packages[] | select(.name == $package)' "$METADATA_FILE")"
  description="$(jq -r '.description // ""' <<<"$package_json")"
  license="$(jq -r '.license // ""' <<<"$package_json")"
  license_file="$(jq -r '.license_file // ""' <<<"$package_json")"
  repository="$(jq -r '.repository // ""' <<<"$package_json")"
  readme="$(jq -r '.readme // ""' <<<"$package_json")"

  if [[ -z "$description" ]]; then
    add_blocker \
      "PACKAGE_DESCRIPTION_MISSING" \
      "$package_name" \
      "" \
      "bd-8nqz.6" \
      "Package '$package_name' has no crates.io description." \
      "Add package.description before publication."
  fi
  if [[ -z "$license" && -z "$license_file" ]]; then
    add_blocker \
      "PACKAGE_LICENSE_MISSING" \
      "$package_name" \
      "" \
      "bd-8nqz.6" \
      "Package '$package_name' declares neither license nor license-file." \
      "Add an SPDX license expression or inherited license-file."
  fi
  if [[ -z "$repository" ]]; then
    add_blocker \
      "PACKAGE_REPOSITORY_MISSING" \
      "$package_name" \
      "" \
      "bd-8nqz.6" \
      "Package '$package_name' has no repository URL." \
      "Add package.repository before publication."
  fi
  if [[ -z "$readme" ]]; then
    add_blocker \
      "PACKAGE_README_MISSING" \
      "$package_name" \
      "" \
      "bd-8nqz.6" \
      "Package '$package_name' has no README in its package metadata." \
      "Add and declare a package README before publication."
  fi

  while IFS= read -r dependency_json; do
    [[ -z "$dependency_json" ]] && continue
    dependency_name="$(jq -r '.name' <<<"$dependency_json")"
    dependency_source="$(jq -r '.source // ""' <<<"$dependency_json")"
    dependency_req="$(jq -r '.req // ""' <<<"$dependency_json")"

    if [[ -n "${IS_WORKSPACE[$dependency_name]:-}" ]]; then
      if [[ -z "$dependency_req" || "$dependency_req" == "*" ]]; then
        add_blocker \
          "INTERNAL_DEPENDENCY_VERSION_REQUIRED" \
          "$package_name" \
          "$dependency_name" \
          "bd-8nqz.6" \
          "Internal dependency '$dependency_name' in '$package_name' has no publishable version requirement." \
          "Add a version requirement matching the candidate dependency version."
      else
        dependency_version="$(
          jq -r --arg package "$dependency_name" \
            '.packages[] | select(.name == $package) | .version' \
            "$METADATA_FILE"
        )"
        case "$dependency_req" in
          "$dependency_version"|"^$dependency_version"|"=$dependency_version") ;;
          *)
            add_blocker \
              "INTERNAL_DEPENDENCY_VERSION_MISMATCH" \
              "$package_name" \
              "$dependency_name" \
              "bd-8nqz.6" \
              "Internal dependency '$dependency_name' in '$package_name' requires '$dependency_req', not candidate '$dependency_version'." \
              "Use the exact candidate version or its caret requirement."
            ;;
        esac
      fi
      if ! package_is_publishable "$dependency_name"; then
        add_blocker \
          "INTERNAL_DEPENDENCY_NOT_PUBLISHABLE" \
          "$package_name" \
          "$dependency_name" \
          "bd-8nqz.6" \
          "Registry package '$package_name' depends on unpublished workspace package '$dependency_name'." \
          "Publish the dependency or remove it from the registry-facing graph."
      fi
    elif [[ -n "$(jq -r '.path // ""' <<<"$dependency_json")" ]]; then
      # A path crate absent from the package census cannot participate in
      # version validation or topological ordering. Do not silently treat
      # an incomplete candidate graph as a registry-resolved dependency.
      add_blocker \
        "PATH_DEPENDENCY_METADATA_MISSING" \
        "$package_name" \
        "$dependency_name" \
        "bd-8nqz.6" \
        "Path dependency '$dependency_name' in '$package_name' is absent from candidate package metadata." \
        "Include the dependency in the publication candidate or use a proven registry dependency."
    elif [[ "$dependency_source" == git+* ]]; then
      bead_id="$(dependency_bead "$dependency_name")"
      if [[ -z "$dependency_req" || "$dependency_req" == "*" ]]; then
        add_blocker \
          "DEPENDENCY_GIT_VERSION_REQUIRED" \
          "$package_name" \
          "$dependency_name" \
          "$bead_id" \
          "Git dependency '$dependency_name' in '$package_name' has no registry version requirement." \
          "Publish a registry-equivalent crate and add its concrete version, or remove the dependency."
      else
        # A version requirement does NOT make a git dependency registry-resolvable.
        # `cargo package` strips the git source and rewrites the dependency to the
        # crates.io crate that owns the same NAME -- which may be an entirely
        # different project. Observed instance (bd-8nqz-6-ft-registry-4hca): the
        # workspace pins `ft-api` at a frankentorch git rev reporting v0.1.0, while
        # crates.io `ft-api` is FifthTry's HTTP client whose ONLY published version
        # is also 0.1.0. Adding `version = "0.1.0"` would therefore satisfy cargo and
        # the no-version arm above while silently binding the published crate to the
        # wrong project. Name identity must be proven by publishing under a name this
        # project owns, not asserted by a version requirement.
        add_blocker \
          "DEPENDENCY_GIT_REGISTRY_NAME_UNPROVEN" \
          "$package_name" \
          "$dependency_name" \
          "$bead_id" \
          "Git dependency '$dependency_name' in '$package_name' carries version requirement '$dependency_req', but a version requirement does not prove the crates.io crate named '$dependency_name' is this project." \
          "Publish under a name this project owns and depend on it via a Cargo package alias (e.g. ft-core = { package = \"frankentorch-core\", version = \"...\" }); do not satisfy packaging by adding a version to a git dependency."
      fi
    fi
  done < <(
    jq -c '
      .dependencies[]
      | select((.kind // "normal") != "dev")
    ' <<<"$package_json"
  )
done

ROOT_VERSION="$(jq -r --arg package "$ROOT_PACKAGE" '.packages[] | select(.name == $package) | .version' "$METADATA_FILE")"
if [[ -n "$RELEASE_TAG" ]]; then
  expected_tag="crates-v${ROOT_VERSION}"
  if [[ "$RELEASE_TAG" != "$expected_tag" ]]; then
    add_blocker \
      "RELEASE_TAG_MISMATCH" \
      "$ROOT_PACKAGE" \
      "" \
      "bd-8nqz.6" \
      "Crate-bundle tag '$RELEASE_TAG' does not match expected '$expected_tag'." \
      "Use the crates-v<facade-version> namespace; package versions remain heterogeneous in the receipt."
  fi
elif [[ "$MODE" == "gate" ]]; then
  add_blocker \
    "RELEASE_TAG_REQUIRED" \
    "$ROOT_PACKAGE" \
    "" \
    "bd-8nqz.6" \
    "Gate mode requires a content-addressed crate-bundle tag." \
    "Pass --release-tag crates-v${ROOT_VERSION}."
fi

generate_live_census() {
  local output_path="$1"
  local entries_file="${TEMP_DIR}/live-census-entries.jsonl"
  : >"$entries_file"

  if ! command -v curl >/dev/null 2>&1 || ! command -v tar >/dev/null 2>&1; then
    add_blocker \
      "REGISTRY_CENSUS_TOOL_MISSING" \
      "" \
      "" \
      "bd-8nqz.6" \
      "Live registry census requires curl and tar." \
      "Install the tools or inject a signed census JSON file."
    jq -n --arg schema "$CENSUS_SCHEMA_VERSION" '{schema: $schema, entries: []}' >"$output_path"
    return
  fi

  for package_name in "${SEQUENCE[@]}"; do
    package_version="$(jq -r --arg package "$package_name" '.packages[] | select(.name == $package) | .version' "$METADATA_FILE")"
    crate_api_response="${TEMP_DIR}/${package_name}-crate-api.json"
    api_response="${TEMP_DIR}/${package_name}-${package_version}-api.json"
    archive_path="${TEMP_DIR}/${package_name}-${package_version}.crate"
    crate_http_status="$(
      curl \
        --silent \
        --show-error \
        --location \
        --retry 3 \
        --retry-all-errors \
        --retry-delay 2 \
        --user-agent "$USER_AGENT" \
        --output "$crate_api_response" \
        --write-out '%{http_code}' \
        "https://crates.io/api/v1/crates/${package_name}" || true
    )"
    max_published_version=""
    if [[ "$crate_http_status" == "200" ]]; then
      local crate_versions_info
      crate_versions_info="$(
        jq -r '
          (.versions // [])[]
          | select((.yanked // false) == false)
          | .num // empty
        ' "$crate_api_response" | evaluate_published_semver_skew "$package_version"
      )"
      max_published_version="${crate_versions_info%%|*}"
      if [[ -z "$max_published_version" ]]; then
        max_published_version="$(jq -r '.crate.max_version // ""' "$crate_api_response")"
        [[ "$max_published_version" != "0.0.0" ]] || max_published_version=""
      fi
    elif [[ "$crate_http_status" != "404" ]]; then
      add_blocker \
        "REGISTRY_CENSUS_QUERY_FAILED" \
        "$package_name" \
        "" \
        "bd-8nqz.6" \
        "crates.io crate metadata query returned HTTP ${crate_http_status:-unknown} for ${package_name}." \
        "Retry from a networked worker or inject a complete census receipt."
    fi

    http_status="$(
      curl \
        --silent \
        --show-error \
        --location \
        --retry 3 \
        --retry-all-errors \
        --retry-delay 2 \
        --user-agent "$USER_AGENT" \
        --output "$api_response" \
        --write-out '%{http_code}' \
        "https://crates.io/api/v1/crates/${package_name}/${package_version}" || true
    )"

    if [[ "$http_status" == "404" ]]; then
      jq -cn \
        --arg name "$package_name" \
        --arg version "$package_version" \
        --arg max_published_version "$max_published_version" \
        '{
          name: $name,
          version: $version,
          status: "unpublished",
          checksum: null,
          source_sha: null,
          source_dirty: null,
          max_published_version: (if $max_published_version == "" then null else $max_published_version end)
        }' >>"$entries_file"
      continue
    fi

    if [[ "$http_status" != "200" ]]; then
      add_blocker \
        "REGISTRY_CENSUS_QUERY_FAILED" \
        "$package_name" \
        "" \
        "bd-8nqz.6" \
        "crates.io census query returned HTTP ${http_status:-unknown} for ${package_name} ${package_version}." \
        "Retry from a networked worker or inject a complete census receipt."
      jq -cn \
        --arg name "$package_name" \
        --arg version "$package_version" \
        --arg max_published_version "$max_published_version" \
        '{
          name: $name,
          version: $version,
          status: "unknown",
          checksum: null,
          source_sha: null,
          source_dirty: null,
          max_published_version: (if $max_published_version == "" then null else $max_published_version end)
        }' >>"$entries_file"
      continue
    fi

    registry_checksum="$(jq -r '.version.checksum // ""' "$api_response")"
    download_status="$(
      curl \
        --silent \
        --show-error \
        --location \
        --retry 3 \
        --retry-all-errors \
        --retry-delay 2 \
        --user-agent "$USER_AGENT" \
        --output "$archive_path" \
        --write-out '%{http_code}' \
        "https://crates.io/api/v1/crates/${package_name}/${package_version}/download" || true
    )"
    if [[ "$download_status" != "200" ]]; then
      add_blocker \
        "REGISTRY_ARCHIVE_DOWNLOAD_FAILED" \
        "$package_name" \
        "" \
        "bd-8nqz.6" \
        "Published archive download returned HTTP ${download_status:-unknown} for ${package_name} ${package_version}." \
        "Retry from a networked worker or inject a complete census receipt."
      jq -cn \
        --arg name "$package_name" \
        --arg version "$package_version" \
        --arg checksum "$registry_checksum" \
        --arg max_published_version "$max_published_version" \
        '{
          name: $name,
          version: $version,
          status: "unknown",
          checksum: (if $checksum == "" then null else $checksum end),
          source_sha: null,
          source_dirty: null,
          max_published_version: (if $max_published_version == "" then null else $max_published_version end)
        }' >>"$entries_file"
      continue
    fi

    archive_checksum="$(sha256_file "$archive_path")"
    if [[ -z "$registry_checksum" || "$archive_checksum" != "$registry_checksum" ]]; then
      add_blocker \
        "REGISTRY_ARCHIVE_CHECKSUM_MISMATCH" \
        "$package_name" \
        "" \
        "bd-8nqz.6" \
        "Downloaded archive checksum does not match crates.io metadata for ${package_name} ${package_version}." \
        "Stop publication and investigate registry or transport integrity."
    fi

    vcs_info_path="$(
      tar -tzf "$archive_path" |
        awk '/\/[.]cargo_vcs_info[.]json$/ && first == "" {first = $0} END {print first}'
    )"
    published_source_sha=""
    published_source_dirty=""
    if [[ -n "$vcs_info_path" ]]; then
      vcs_info_json="$(tar -xOzf "$archive_path" "$vcs_info_path")"
      published_source_sha="$(jq -r '.git.sha1 // ""' <<<"$vcs_info_json")"
      published_source_dirty="$(jq -r '.git.dirty // false' <<<"$vcs_info_json")"
    fi
    if [[ ! "$published_source_sha" =~ ^[0-9a-f]{40}$ ]]; then
      add_blocker \
        "PUBLISHED_PROVENANCE_MISSING" \
        "$package_name" \
        "" \
        "bd-8nqz.6" \
        "Published ${package_name} ${package_version} lacks a usable .cargo_vcs_info.json source SHA." \
        "Treat the version as occupied and choose a new version."
    fi

    jq -cn \
      --arg name "$package_name" \
      --arg version "$package_version" \
      --arg checksum "$archive_checksum" \
      --arg source_sha "$published_source_sha" \
      --argjson source_dirty "${published_source_dirty:-null}" \
      --arg max_published_version "$max_published_version" \
      '{
        name: $name,
        version: $version,
        status: "published",
        checksum: $checksum,
        source_sha: (if $source_sha == "" then null else $source_sha end),
        source_dirty: $source_dirty,
        max_published_version: (if $max_published_version == "" then null else $max_published_version end)
      }' >>"$entries_file"
  done

  jq -s \
    --arg schema "$CENSUS_SCHEMA_VERSION" \
    --arg endpoint "https://crates.io/api/v1/crates" \
    '{
      schema: $schema,
      registry: "crates.io",
      endpoint: $endpoint,
      entries: .
    }' "$entries_file" >"$output_path"
}

CENSUS_FILE=""
if [[ "$REGISTRY_CENSUS" == "live" ]]; then
  CENSUS_FILE="${TEMP_DIR}/registry-census-live.json"
  generate_live_census "$CENSUS_FILE"
elif [[ -n "$REGISTRY_CENSUS" ]]; then
  CENSUS_FILE="$REGISTRY_CENSUS"
fi

if [[ -n "$CENSUS_FILE" ]]; then
  if [[ ! -f "$CENSUS_FILE" ]]; then
    echo "ERROR: registry census file not found: $CENSUS_FILE" >&2
    exit 2
  fi
  if ! jq -e \
    --arg schema "$CENSUS_SCHEMA_VERSION" \
    '.schema == $schema and (.entries | type == "array")' \
    "$CENSUS_FILE" >/dev/null; then
    echo "ERROR: invalid registry census JSON: $CENSUS_FILE" >&2
    exit 2
  fi

  duplicate_registry_entries="$(
    jq -r '
      .entries
      | group_by([.name, .version])
      | .[]
      | select(length > 1)
      | "\(.[0].name) \(.[0].version)"
    ' "$CENSUS_FILE"
  )"
  if [[ -n "$duplicate_registry_entries" ]]; then
    add_blocker \
      "REGISTRY_CENSUS_DUPLICATE" \
      "" \
      "" \
      "bd-8nqz.6" \
      "Registry census contains duplicate crate/version entries: ${duplicate_registry_entries//$'\n'/, }." \
      "Regenerate a one-row-per-crate-version census."
  fi
elif [[ "$MODE" == "gate" ]]; then
  add_blocker \
    "REGISTRY_CENSUS_REQUIRED" \
    "" \
    "" \
    "bd-8nqz.6" \
    "Gate mode has no registry census, so occupied versions cannot be authenticated." \
    "Pass --registry-census live or an independently captured census JSON."
fi

for position in "${!SEQUENCE[@]}"; do
  package_name="${SEQUENCE[$position]}"
  package_json="$(jq -c --arg package "$package_name" '.packages[] | select(.name == $package)' "$METADATA_FILE")"
  package_version="$(jq -r '.version' <<<"$package_json")"
  manifest_path="$(jq -r '.manifest_path' <<<"$package_json")"
  relative_manifest="$manifest_path"
  if [[ "$manifest_path" == "$WORKSPACE_ROOT/"* ]]; then
    relative_manifest="${manifest_path#"$WORKSPACE_ROOT/"}"
  fi

  mapfile -t internal_dependencies < <(
    package_internal_dependencies "$package_name" |
      while IFS= read -r dependency_name; do
        if [[ -n "${IN_SCOPE[$dependency_name]:-}" ]]; then
          printf '%s\n' "$dependency_name"
        fi
      done
  )
  if (( ${#internal_dependencies[@]} == 0 )); then
    dependencies_json='[]'
  else
    dependencies_json="$(printf '%s\n' "${internal_dependencies[@]}" | jq -R -s 'split("\n") | map(select(length > 0))')"
  fi

  registry_status="not_checked"
  registry_checksum=""
  registry_source_sha=""
  registry_source_dirty=""
  registry_max_published_version=""
  action="unknown"
  if [[ -n "$CENSUS_FILE" ]]; then
    entry_count="$(
      jq --arg name "$package_name" --arg version "$package_version" \
        '[.entries[] | select(.name == $name and .version == $version)] | length' \
        "$CENSUS_FILE"
    )"
    if [[ "$entry_count" != "1" ]]; then
      add_blocker \
        "REGISTRY_CENSUS_ENTRY_MISSING" \
        "$package_name" \
        "" \
        "bd-8nqz.6" \
        "Registry census does not contain exactly one entry for ${package_name} ${package_version}." \
        "Regenerate a complete census for the exact publication plan."
      registry_status="unknown"
      action="blocked"
    else
      registry_status="$(
        jq -r --arg name "$package_name" --arg version "$package_version" \
          '.entries[] | select(.name == $name and .version == $version) | .status' \
          "$CENSUS_FILE"
      )"
      registry_checksum="$(
        jq -r --arg name "$package_name" --arg version "$package_version" \
          '.entries[] | select(.name == $name and .version == $version) | .checksum // ""' \
          "$CENSUS_FILE"
      )"
      registry_source_sha="$(
        jq -r --arg name "$package_name" --arg version "$package_version" \
          '.entries[] | select(.name == $name and .version == $version) | .source_sha // ""' \
          "$CENSUS_FILE"
      )"
      registry_source_dirty="$(
        jq -r --arg name "$package_name" --arg version "$package_version" \
          '.entries[] | select(.name == $name and .version == $version) | .source_dirty // false' \
          "$CENSUS_FILE"
      )"

      case "$registry_status" in
        unpublished)
          action="publish"
          ;;
        published)
          if [[ "$registry_source_dirty" == "true" ]]; then
            action="blocked_dirty_publication"
            add_blocker \
              "PUBLISHED_VERSION_DIRTY_SOURCE" \
              "$package_name" \
              "" \
              "bd-8nqz.6" \
              "Version ${package_name} ${package_version} was published from a dirty worktree." \
              "Treat the version as occupied and choose a new version."
          elif [[ "$registry_source_sha" == "$SOURCE_SHA" ]]; then
            candidate_target_dir="${TEMP_DIR}/candidate-package-target"
            package_log="${TEMP_DIR}/${package_name}-${package_version}-package.log"
            if (
              cd "$ROOT_DIR"
              CARGO_TARGET_DIR="$candidate_target_dir" \
                cargo package \
                  --locked \
                  --no-verify \
                  -p "$package_name"
            ) >"$package_log" 2>&1; then
              candidate_archive="${candidate_target_dir}/package/${package_name}-${package_version}.crate"
              if [[ ! -f "$candidate_archive" ]]; then
                action="blocked"
                add_blocker \
                  "CANDIDATE_PACKAGE_ARCHIVE_MISSING" \
                  "$package_name" \
                  "" \
                  "bd-8nqz.6" \
                  "Cargo succeeded but emitted no candidate archive for ${package_name} ${package_version}." \
                  "Inspect ${package_log} and Cargo target-directory handling."
              else
                candidate_checksum="$(sha256_file "$candidate_archive")"
                if [[ -n "$registry_checksum" && "$candidate_checksum" == "$registry_checksum" ]]; then
                  action="skip_exact_archive"
                else
                  action="blocked_content_mismatch"
                  add_blocker \
                    "PUBLISHED_VERSION_CONTENT_MISMATCH" \
                    "$package_name" \
                    "" \
                    "bd-8nqz.6" \
                    "Version ${package_name} ${package_version} names the candidate source SHA but its archive checksum differs." \
                    "Treat the version as occupied and choose a new version."
                fi
              fi
            else
              action="blocked"
              add_blocker \
                "CANDIDATE_PACKAGE_CHECKSUM_FAILED" \
                "$package_name" \
                "" \
                "bd-8nqz.6" \
                "Could not build the candidate archive needed to authenticate existing ${package_name} ${package_version}." \
                "Inspect ${package_log}; never accept source SHA alone as exact package identity."
            fi
          else
            action="blocked_version_reuse"
            add_blocker \
              "PUBLISHED_VERSION_SOURCE_MISMATCH" \
              "$package_name" \
              "" \
              "bd-8nqz.6" \
              "Version ${package_name} ${package_version} is already published from source ${registry_source_sha:-unknown}, not candidate ${SOURCE_SHA}." \
              "Bump the crate version and every dependent internal requirement."
          fi
          ;;
        unknown)
          action="blocked"
          add_blocker \
            "REGISTRY_CENSUS_STATUS_UNKNOWN" \
            "$package_name" \
            "" \
            "bd-8nqz.6" \
            "Registry status is unknown for ${package_name} ${package_version}." \
            "Repeat or independently supply the registry census."
          ;;
        *)
          action="blocked"
          add_blocker \
            "REGISTRY_CENSUS_STATUS_INVALID" \
            "$package_name" \
            "" \
            "bd-8nqz.6" \
            "Registry census uses invalid status '$registry_status' for ${package_name} ${package_version}." \
            "Use published, unpublished, or unknown."
          ;;
      esac

      skew_eval="$(
        jq -r --arg name "$package_name" '
          .entries[]
          | select(.name == $name)
          | (.max_published_version // empty),
            (if .status == "published" then .version else empty end)
        ' "$CENSUS_FILE" | evaluate_published_semver_skew "$package_version"
      )"
      registry_max_published_version="${skew_eval%%|*}"
      registry_is_regression="${skew_eval##*|}"
      if [[ "$registry_is_regression" == "true" ]]; then
        if [[ "$action" == "publish" || "$action" == "skip_exact_archive" ]]; then
          action="blocked_version_regression"
        fi
        add_blocker \
          "PUBLISHED_VERSION_REGRESSION" \
          "$package_name" \
          "" \
          "bd-dsbym" \
          "Candidate ${package_name} ${package_version} is behind already-published crates.io version ${registry_max_published_version} (hotfix or out-of-band publication skew)." \
          "Reconcile the published ${registry_max_published_version} release into main and bump ${package_name} (and every dependent internal requirement) above ${registry_max_published_version}."
      fi
    fi
  fi

  jq -cn \
    --argjson position "$position" \
    --arg name "$package_name" \
    --arg version "$package_version" \
    --arg manifest "$relative_manifest" \
    --argjson dependencies "$dependencies_json" \
    --arg registry_status "$registry_status" \
    --arg registry_checksum "$registry_checksum" \
    --arg registry_source_sha "$registry_source_sha" \
    --arg registry_source_dirty "$registry_source_dirty" \
    --arg registry_max_published_version "$registry_max_published_version" \
    --arg action "$action" \
    '{
      position: $position,
      name: $name,
      version: $version,
      manifest: $manifest,
      internal_dependencies: $dependencies,
      registry: {
        status: $registry_status,
        checksum: (if $registry_checksum == "" then null else $registry_checksum end),
        source_sha: (if $registry_source_sha == "" then null else $registry_source_sha end),
        source_dirty: (
          if $registry_source_dirty == ""
          then null
          else ($registry_source_dirty == "true")
          end
        ),
        max_published_version: (
          if $registry_max_published_version == ""
          then null
          else $registry_max_published_version
          end
        )
      },
      action: $action
    }' >>"$PACKAGES_FILE"
done

if [[ -z "$OUTPUT_FILE" ]]; then
  OUTPUT_DIR="/tmp/frankensearch-crates-publish-contract/${SOURCE_SHA:0:12}"
  mkdir -p "$OUTPUT_DIR"
  OUTPUT_FILE="${OUTPUT_DIR}/publish-plan.json"
else
  mkdir -p "$(dirname "$OUTPUT_FILE")"
fi

BLOCKERS_JSON="$(jq -s 'sort_by(.code, .package, .dependency) | unique' "$BLOCKERS_FILE")"
PACKAGES_JSON="$(jq -s 'sort_by(.position)' "$PACKAGES_FILE")"
BLOCKER_COUNT="$(jq 'length' <<<"$BLOCKERS_JSON")"
if (( BLOCKER_COUNT == 0 )); then
  if [[ -n "$CENSUS_FILE" ]]; then
    STATUS="ready"
  else
    STATUS="incomplete"
  fi
else
  STATUS="blocked"
fi

RUSTC_VERSION="$(rustc -V)"
CARGO_VERSION="$(cargo -V)"
GENERATED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

jq -n \
  --arg schema "$SCHEMA_VERSION" \
  --arg mode "$MODE" \
  --arg scope "$SCOPE" \
  --arg status "$STATUS" \
  --arg root_package "$ROOT_PACKAGE" \
  --arg root_version "$ROOT_VERSION" \
  --arg release_tag "$RELEASE_TAG" \
  --arg source_sha "$SOURCE_SHA" \
  --argjson source_dirty "$SOURCE_DIRTY" \
  --argjson source_untracked_files "$SOURCE_UNTRACKED_FILES_JSON" \
  --arg lockfile_sha256 "$LOCKFILE_SHA" \
  --arg rustc "$RUSTC_VERSION" \
  --arg cargo "$CARGO_VERSION" \
  --arg generated_at "$GENERATED_AT" \
  --argjson packages "$PACKAGES_JSON" \
  --argjson blockers "$BLOCKERS_JSON" \
  '{
    schema: $schema,
    mode: $mode,
    scope: $scope,
    status: $status,
    root_package: {
      name: $root_package,
      version: $root_version
    },
    release: {
      tag: (if $release_tag == "" then null else $release_tag end),
      tag_namespace: "crates-v<facade-version>",
      heterogeneous_package_versions: true
    },
    source: {
      git_sha: $source_sha,
      tracked_worktree_dirty: $source_dirty,
      non_ignored_untracked_files: $source_untracked_files,
      cargo_lock_sha256: (if $lockfile_sha256 == "" then null else $lockfile_sha256 end),
      rustc: $rustc,
      cargo: $cargo
    },
    generated_at: $generated_at,
    packages: $packages,
    blockers: $blockers,
    blocker_codes: ($blockers | map(.code) | unique)
  }' >"$OUTPUT_FILE"

echo "publish-contract status: $STATUS"
echo "publish scope: $SCOPE (${#SEQUENCE[@]} packages)"
echo "receipt: $OUTPUT_FILE"
if (( BLOCKER_COUNT > 0 )); then
  jq -r '.[] | "BLOCKED [\(.code)] \(.message)"' <<<"$BLOCKERS_JSON" >&2
fi

if [[ "$MODE" == "gate" && "$STATUS" != "ready" ]]; then
  exit 1
fi
