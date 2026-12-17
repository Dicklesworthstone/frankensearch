#!/usr/bin/env bash
set -euo pipefail

MODE="all"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCHEMA="$ROOT_DIR/schemas/fsfs-packaging-release-install-v1.schema.json"
FAILURES=0
INSTALLER_EXPECTED_PROFILE="${FSFS_INSTALL_EXPECTED_PROFILE:-semantic-loaders}"
DSR_ARTIFACT_DIR=""
DSR_VERSION=""
DSR_SOURCE_REVISION=""
DSR_MINISIGN="minisign"
DSR_OPTIONS_SET=0
PROXY_BINARY=""
PROXY_BINARY_SHA256=""
PROXY_WORK_DIR=""
PROXY_OPTIONS_SET=0
PROXY_EXTRA_ARGS=()

case "$INSTALLER_EXPECTED_PROFILE" in
  semantic-loaders|explicit-lite) ;;
  *)
    echo "ERROR: invalid FSFS_INSTALL_EXPECTED_PROFILE '$INSTALLER_EXPECTED_PROFILE' (expected semantic-loaders|explicit-lite)" >&2
    exit 2
    ;;
esac

usage() {
  cat <<USAGE
Usage: scripts/check_fsfs_packaging_release_install_contract.sh [--mode unit|integration|e2e|installer-behavior|installer|model-features|all|dsr-tests|dsr-release|proxy-binary-tests|proxy-binary]

Validates fsfs packaging/release/install fixtures and model-feature boundaries.

dsr-tests runs fixture orchestration regressions, not release qualification.
dsr-release requires --artifact-dir DIR --version VERSION --source-revision FULL_SHA
and accepts --minisign PATH (default: minisign). It verifies the existing signed
50-file DSR inventory without executing binaries, changing the old schema's
platform obligations, or publishing anything.

proxy-binary requires --binary PATH --expected-sha256 DIGEST --work-dir NEW_DIR.
It executes that exact fsfs binary against real loopback proxy peers.
Optional --expected-version VERSION and --deadline-seconds N constrain the run.
--provision additionally downloads and verifies the pinned 31 MB Potion 8M model
through live forwarding proxies; it requires working external HTTPS access.
--provision-deadline-seconds N bounds each live acquisition (default: 180).
Wire checks alone do not prove complete provisioning or direct-egress isolation.
proxy-binary-tests exercises the protocol peer and runner's fixture regressions.
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      if [[ $# -lt 2 || -z "$2" ]]; then
        echo "ERROR: --mode requires a value" >&2
        exit 2
      fi
      MODE="${2:-}"
      shift 2
      ;;
    --binary|--expected-sha256|--work-dir|--expected-version|--deadline-seconds|--provision-deadline-seconds)
      if [[ $# -lt 2 || -z "$2" ]]; then
        echo "ERROR: $1 requires a value" >&2
        exit 2
      fi
      case "$1" in
        --binary) PROXY_BINARY="$2" ;;
        --expected-sha256) PROXY_BINARY_SHA256="$2" ;;
        --work-dir) PROXY_WORK_DIR="$2" ;;
        --expected-version|--deadline-seconds|--provision-deadline-seconds) PROXY_EXTRA_ARGS+=("$1" "$2") ;;
      esac
      PROXY_OPTIONS_SET=1
      shift 2
      ;;
    --provision)
      PROXY_EXTRA_ARGS+=("--provision")
      PROXY_OPTIONS_SET=1
      shift
      ;;
    --artifact-dir|--version|--source-revision|--minisign)
      if [[ $# -lt 2 || -z "$2" ]]; then
        echo "ERROR: $1 requires a value" >&2
        exit 2
      fi
      case "$1" in
        --artifact-dir) DSR_ARTIFACT_DIR="$2" ;;
        --version) DSR_VERSION="$2" ;;
        --source-revision) DSR_SOURCE_REVISION="$2" ;;
        --minisign) DSR_MINISIGN="$2" ;;
      esac
      DSR_OPTIONS_SET=1
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "$MODE" in
  unit|integration|e2e|installer-behavior|installer|model-features|all|dsr-tests|dsr-release|proxy-binary-tests|proxy-binary) ;;
  *)
    echo "ERROR: invalid mode '$MODE' (see --help)" >&2
    exit 2
    ;;
esac

if [[ "$PROXY_OPTIONS_SET" -ne 0 && "$MODE" != "proxy-binary" ]]; then
  echo "ERROR: binary/hash/work-dir/provision options require --mode proxy-binary" >&2
  exit 2
fi
if [[ "$MODE" == "proxy-binary" ]]; then
  if [[ "$DSR_OPTIONS_SET" -ne 0 ]]; then
    echo "ERROR: staged DSR artifact options cannot be used with --mode proxy-binary" >&2
    exit 2
  fi
  if [[ -z "$PROXY_BINARY" || -z "$PROXY_BINARY_SHA256" || -z "$PROXY_WORK_DIR" ]]; then
    echo "ERROR: proxy-binary requires --binary, --expected-sha256, and --work-dir" >&2
    exit 2
  fi
  exec python3 -B "$ROOT_DIR/scripts/check_fsfs_proxy_binary.py" \
    --binary "$PROXY_BINARY" --expected-sha256 "$PROXY_BINARY_SHA256" \
    --work-dir "$PROXY_WORK_DIR" "${PROXY_EXTRA_ARGS[@]}"
fi

if [[ "$MODE" == "dsr-release" ]]; then
  if [[ -z "$DSR_ARTIFACT_DIR" || -z "$DSR_VERSION" || -z "$DSR_SOURCE_REVISION" ]]; then
    echo "ERROR: dsr-release requires --artifact-dir, --version, and --source-revision" >&2
    exit 2
  fi
  exec python3 -B "$ROOT_DIR/scripts/check_fsfs_dsr_release.py" \
    --artifact-dir "$DSR_ARTIFACT_DIR" --version "$DSR_VERSION" \
    --source-revision "$DSR_SOURCE_REVISION" --minisign "$DSR_MINISIGN"
fi
if [[ "$DSR_OPTIONS_SET" -ne 0 ]]; then
  echo "ERROR: artifact/version/source/verifier options require --mode dsr-release" >&2
  exit 2
fi
if [[ "$MODE" == "dsr-tests" ]]; then
  exec python3 -B "$ROOT_DIR/scripts/test_fsfs_dsr_release.py"
fi
if [[ "$MODE" == "proxy-binary-tests" ]]; then
  exec python3 -B "$ROOT_DIR/scripts/test_fsfs_proxy_binary.py"
fi

if [[ "$MODE" != "model-features" ]]; then
  if [[ ! -f "$SCHEMA" ]]; then
    echo "ERROR: schema not found: $SCHEMA" >&2
    exit 2
  fi
fi

# jsonschema tool resolution: the standalone `jsonschema` CLI was removed in
# python-jsonschema 4.x, so modern runners ship only the module. Accept either.
if command -v jsonschema >/dev/null 2>&1; then
  JSONSCHEMA_MODE="cli"
elif python3 -c 'import jsonschema' >/dev/null 2>&1; then
  JSONSCHEMA_MODE="module"
else
  echo "ERROR: no jsonschema validator found: install the python3 jsonschema module (python3 -m pip install jsonschema)" >&2
  exit 2
fi

jsonschema_validate() {
  local file="$1"
  if [[ "${JSONSCHEMA_MODE}" == "cli" ]]; then
    jsonschema -i "$file" "$SCHEMA" >/dev/null 2>&1
  else
    python3 - "$file" "$SCHEMA" >/dev/null 2>&1 <<'PY'
import json
import sys

import jsonschema

with open(sys.argv[1], encoding="utf-8") as handle:
    instance = json.load(handle)
with open(sys.argv[2], encoding="utf-8") as handle:
    schema = json.load(handle)
jsonschema.validate(instance, schema)
PY
  fi
}

check_valid() {
  local scope="$1"
  local file="$2"
  if jsonschema_validate "$file"; then
    echo "[$scope][OK]   valid fixture accepted: $file"
  else
    echo "[$scope][FAIL] valid fixture rejected: $file"
    FAILURES=$((FAILURES + 1))
  fi
}

check_invalid() {
  local scope="$1"
  local file="$2"
  if jsonschema_validate "$file"; then
    echo "[$scope][FAIL] invalid fixture unexpectedly accepted: $file"
    FAILURES=$((FAILURES + 1))
  else
    echo "[$scope][OK]   invalid fixture rejected: $file"
  fi
}

check_unit() {
  echo "[unit] validating release matrix, artifact naming, and policy coverage"
  check_valid "unit" "$ROOT_DIR/schemas/fixtures/fsfs-packaging-release-install-contract-v1.json"
  check_invalid "unit" "$ROOT_DIR/schemas/fixtures-invalid/fsfs-packaging-release-install-invalid-missing-target-v1.json"
}

check_integration() {
  echo "[integration] validating release manifest artifact + checksum envelope"
  check_valid "integration" "$ROOT_DIR/schemas/fixtures/fsfs-packaging-release-install-release-manifest-v1.json"
  check_invalid "integration" "$ROOT_DIR/schemas/fixtures-invalid/fsfs-packaging-release-install-invalid-missing-integrity-v1.json"
}

check_e2e() {
  echo "[e2e] validating upgrade path and rollback telemetry expectations"
  check_valid "e2e" "$ROOT_DIR/schemas/fixtures/fsfs-packaging-release-install-upgrade-plan-v1.json"
}

check_installer_behavior() {
  if ! bash "$ROOT_DIR/tests/installer/native_semantic_source.sh"; then
    echo "[installer][FAIL] native semantic source route"
    FAILURES=$((FAILURES + 1))
  fi
  local installer="$ROOT_DIR/install.sh"
  local archive="$ROOT_DIR/README.md"
  local expected=""
  local installer_shell="${FSFS_INSTALL_TEST_BASH:-bash}"
  local candidate success_executable="" failure_executable=""

  # macOS does not provide /bin/true or /bin/false. Resolve the external
  # utilities from the two standard locations instead of creating a temporary
  # scripted binary that this read-only behavior probe cannot safely clean up.
  for candidate in /usr/bin/true /bin/true; do
    if [[ -x "$candidate" ]]; then
      success_executable="$candidate"
      break
    fi
  done
  for candidate in /usr/bin/false /bin/false; do
    if [[ -x "$candidate" ]]; then
      failure_executable="$candidate"
      break
    fi
  done
  if [[ -z "$success_executable" || -z "$failure_executable" ]]; then
    echo "[installer][FAIL] checker requires external true and false utilities"
    FAILURES=$((FAILURES + 1))
    return
  fi

  echo "[installer] exercising fail-closed checksum and profile routing behavior"
  if command -v sha256sum >/dev/null 2>&1; then
    expected=$(sha256sum -- "$archive" | awk '{print $1}')
  elif command -v shasum >/dev/null 2>&1; then
    expected=$(shasum -a 256 -- "$archive" | awk '{print $1}')
  else
    echo "[installer][FAIL] checker requires sha256sum or shasum for the positive checksum case"
    FAILURES=$((FAILURES + 1))
    return
  fi

  if FSFS_INSTALL_CONTRACT_TEST=1 "$installer_shell" "$installer" checksum "$archive" "$expected" >/dev/null; then
    echo "[installer][OK]   matching release checksum admitted"
  else
    echo "[installer][FAIL] matching release checksum rejected"
    FAILURES=$((FAILURES + 1))
  fi

  if FSFS_INSTALL_CONTRACT_TEST=1 "$installer_shell" "$installer" checksum "$archive" "$(printf '0%.0s' {1..64})" >/dev/null 2>&1; then
    echo "[installer][FAIL] checksum mismatch unexpectedly admitted"
    FAILURES=$((FAILURES + 1))
  else
    echo "[installer][OK]   checksum mismatch rejected"
  fi

  if FSFS_INSTALL_CONTRACT_TEST=1 "$installer_shell" "$installer" checksum "$archive" "$expected" none >/dev/null 2>&1; then
    echo "[installer][FAIL] missing SHA-256 tool unexpectedly admitted"
    FAILURES=$((FAILURES + 1))
  else
    echo "[installer][OK]   missing SHA-256 tool fails closed"
  fi

  if FSFS_INSTALL_CONTRACT_TEST=1 "$installer_shell" "$installer" manifest "$ROOT_DIR/README.md" "missing-release-artifact.tar.xz" >/dev/null 2>&1; then
    echo "[installer][FAIL] missing checksum manifest entry unexpectedly admitted"
    FAILURES=$((FAILURES + 1))
  else
    echo "[installer][OK]   missing checksum manifest entry fails closed"
  fi

  if FSFS_INSTALL_CONTRACT_TEST=1 "$installer_shell" "$installer" sidecar "$installer/missing.sha256" >/dev/null 2>&1; then
    echo "[installer][FAIL] absent checksum sidecar unexpectedly admitted"
    FAILURES=$((FAILURES + 1))
  else
    echo "[installer][OK]   absent checksum sidecar fails closed"
  fi

  local actual_route expected_route route_case explicit_lite full_artifact target
  for route_case in \
    "0 1 x86_64-unknown-linux-musl artifact-full" \
    "1 0 x86_64-apple-darwin source-lite" \
    "0 0 x86_64-unknown-linux-musl source-default" \
    "0 0 aarch64-apple-darwin source-default" \
    "0 1 x86_64-apple-darwin unsupported-semantic" \
    "0 0 x86_64-apple-darwin unsupported-semantic"; do
    read -r explicit_lite full_artifact target expected_route <<<"$route_case"
    if actual_route=$(FSFS_INSTALL_CONTRACT_TEST=1 "$installer_shell" "$installer" route "$explicit_lite" "$full_artifact" "$target") \
      && [[ "$actual_route" == "$expected_route" ]]; then
      echo "[installer][OK]   route target=$target lite=$explicit_lite artifact=$full_artifact -> $actual_route"
    else
      echo "[installer][FAIL] route target=$target lite=$explicit_lite artifact=$full_artifact expected=$expected_route actual=${actual_route:-<error>}"
      FAILURES=$((FAILURES + 1))
    fi
  done

  # GH#36 (bd-olu0i): Linux target-triple routing. The semantic (default)
  # profile resolves the -gnu triple on glibc hosts because the published full
  # artifact is glibc-linked (ort has no musl distribution); --lite stays on
  # the statically-linked musl artifact regardless of host libc, and musl-only
  # hosts keep musl for the semantic profile (loud source fallback downstream).
  local actual_target expected_target target_case lite arch glibc
  for target_case in \
    "0 x86_64 1 x86_64-unknown-linux-gnu" \
    "0 x86_64 0 x86_64-unknown-linux-musl" \
    "1 x86_64 1 x86_64-unknown-linux-musl" \
    "1 x86_64 0 x86_64-unknown-linux-musl" \
    "0 aarch64 1 aarch64-unknown-linux-gnu" \
    "1 aarch64 1 aarch64-unknown-linux-musl"; do
    read -r lite arch glibc expected_target <<<"$target_case"
    if actual_target=$(FSFS_INSTALL_CONTRACT_TEST=1 "$installer_shell" "$installer" linux-target "$lite" "$arch" "$glibc") \
      && [[ "$actual_target" == "$expected_target" ]]; then
      echo "[installer][OK]   linux-target lite=$lite arch=$arch glibc=$glibc -> $actual_target"
    else
      echo "[installer][FAIL] linux-target lite=$lite arch=$arch glibc=$glibc expected=$expected_target actual=${actual_target:-<error>}"
      FAILURES=$((FAILURES + 1))
    fi
  done

  local unsupported_output unsupported_status
  unsupported_status=0
  unsupported_output=$(FSFS_INSTALL_CONTRACT_TEST=1 "$installer_shell" "$installer" unsupported x86_64-apple-darwin 2>&1) \
    || unsupported_status=$?
  if [[ "$unsupported_status" -eq 78 \
    && "$unsupported_output" == *"unsupported_platform"* \
    && "$unsupported_output" == *"--lite"* ]]; then
    echo "[installer][OK]   Intel macOS semantic install fails with typed actionable EX_CONFIG"
  else
    echo "[installer][FAIL] Intel macOS unsupported outcome status=$unsupported_status output=$unsupported_output"
    FAILURES=$((FAILURES + 1))
  fi

  if FSFS_INSTALL_CONTRACT_TEST=1 "$installer_shell" "$installer" provision "$success_executable" >/dev/null 2>&1; then
    echo "[installer][FAIL] empty verification output admitted a semantic candidate"
    FAILURES=$((FAILURES + 1))
  else
    echo "[installer][OK]   empty verification output cannot establish either loader"
  fi

  if FSFS_INSTALL_CONTRACT_TEST=1 \
    "$installer_shell" "$installer" provision "$failure_executable" >/dev/null 2>&1; then
    echo "[installer][FAIL] staged semantic provisioning failure unexpectedly admitted"
    FAILURES=$((FAILURES + 1))
  else
    echo "[installer][OK]   staged semantic provisioning failure preserves the destination path"
  fi

  # A runnable non-fsfs executable is not a valid release candidate.
  if FSFS_INSTALL_CONTRACT_TEST=1 VERSION=v9.9.9 "$installer_shell" "$installer" verify-staged "$success_executable"; then
    echo "[installer][FAIL] staged verification accepted a non-fsfs executable"
    FAILURES=$((FAILURES + 1))
  else
    echo "[installer][OK]   staged verification rejects a non-fsfs executable"
  fi

  if FSFS_INSTALL_CONTRACT_TEST=1 \
    "$installer_shell" "$installer" verify-staged "$failure_executable" >/dev/null 2>&1; then
    echo "[installer][FAIL] staged binary verification failure unexpectedly admitted"
    FAILURES=$((FAILURES + 1))
  else
    echo "[installer][OK]   staged binary verification fails before destination replacement"
  fi

  local quiet_output no_color_output
  quiet_output=$(NO_COLOR=1 FSFS_INSTALL_CONTRACT_TEST=1 "$installer_shell" "$installer" output-mode 1 2>&1)
  if [[ "$quiet_output" == *"error-output" ]] \
    && [[ "$quiet_output" != *"info-output"* ]] \
    && [[ "$quiet_output" != *"ok-output"* ]] \
    && [[ "$quiet_output" != *"warn-output"* ]]; then
    echo "[installer][OK]   quiet mode suppresses routine output while retaining errors"
  else
    echo "[installer][FAIL] quiet mode output contract violated: ${quiet_output:-<empty>}"
    FAILURES=$((FAILURES + 1))
  fi

  no_color_output=$(NO_COLOR=1 FSFS_INSTALL_CONTRACT_TEST=1 "$installer_shell" "$installer" output-mode 0 2>&1)
  if [[ "$no_color_output" == *"info-output"* ]] \
    && [[ "$no_color_output" == *"ok-output"* ]] \
    && [[ "$no_color_output" == *"warn-output"* ]] \
    && [[ "$no_color_output" == *"error-output"* ]] \
    && [[ "$no_color_output" != *$'\033'* ]]; then
    echo "[installer][OK]   NO_COLOR output is complete and escape-free"
  else
    echo "[installer][FAIL] NO_COLOR output contract violated"
    FAILURES=$((FAILURES + 1))
  fi

  if python3 - "$installer" <<'PY'
import pathlib
import sys

installer = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")
required = (
    'if [ "$NO_COLOR_MODE" -eq 1 ]; then\n    printf \'\\nfsfs installer',
    '&& [ "$NO_COLOR_MODE" -eq 0 ] && [ "$QUIET" -eq 0 ]; then',
    'elif [ -t 1 ] && [ "$NO_COLOR_MODE" -eq 0 ] && [ "$QUIET" -eq 0 ]; then',
    'if [ "$QUIET" -eq 0 ]; then\nif [ "$NO_COLOR_MODE" -eq 1 ]; then\n  printf \'\\nInstallation complete!',
)
missing = [marker for marker in required if marker not in installer]
raise SystemExit(bool(missing))
PY
  then
    echo "[installer][OK]   NO_COLOR covers banner, progress, and completion renderers"
  else
    echo "[installer][FAIL] NO_COLOR renderer routing is incomplete"
    FAILURES=$((FAILURES + 1))
  fi
}

# Contract "Install UX Expectations": preflight MUST cover platform support,
# disk floor, destination permissions, endpoint reachability (unless --offline),
# and existing-install detection; flags MUST include --force.
check_installer_preflight() {
  local installer="$ROOT_DIR/install.sh"
  local installer_shell="${FSFS_INSTALL_TEST_BASH:-bash}"
  local work parsed status output

  echo "[installer] exercising preflight, argument, and stream contracts"
  work=$(mktemp -d)

  # --- argument parsing -----------------------------------------------------
  if parsed=$(FSFS_INSTALL_CONTRACT_TEST=1 "$installer_shell" "$installer" args \
      --version v1.2.3 --dest "$work/bin" --force --offline --verify 2>/dev/null) \
    && [[ "$parsed" == *"version=v1.2.3"* ]] \
    && [[ "$parsed" == *"force=1"* ]] \
    && [[ "$parsed" == *"offline=1"* ]] \
    && [[ "$parsed" == *"verify=1"* ]]; then
    echo "[installer][OK]   --force and --offline are recognized installer flags"
  else
    echo "[installer][FAIL] contract-required flags not parsed: ${parsed:-<error>}"
    FAILURES=$((FAILURES + 1))
  fi

  # Since f8e4ca47 (GH#36) --lite resolves the PREBUILT model-free artifact:
  # lite=1 must be set and from_source must stay 0 at parse time (the source
  # build is only the loud fallback when the lite artifact cannot be fetched).
  # The previous form of this witness asserted the pre-f8e4ca47 semantics
  # (from_source=1) and was red against the shipped installer.
  if parsed=$(FSFS_INSTALL_CONTRACT_TEST=1 "$installer_shell" "$installer" args --lite 2>/dev/null) \
    && [[ "$parsed" == *"lite=1"* ]] && [[ "$parsed" == *"from_source=0"* ]]; then
    echo "[installer][OK]   --lite resolves the prebuilt model-free artifact route"
  else
    echo "[installer][FAIL] --lite must set lite=1 with from_source=0 (prebuilt artifact route): ${parsed:-<error>}"
    FAILURES=$((FAILURES + 1))
  fi

  status=0
  output=$(FSFS_INSTALL_CONTRACT_TEST=1 "$installer_shell" "$installer" args --liet 2>&1) || status=$?
  if [[ "$status" -eq 2 && "$output" == *"Unknown installer argument: --liet"* ]]; then
    echo "[installer][OK]   an unrecognized flag is rejected instead of silently ignored"
  else
    echo "[installer][FAIL] unknown flag not rejected status=$status output=${output:-<empty>}"
    FAILURES=$((FAILURES + 1))
  fi

  status=0
  output=$(FSFS_INSTALL_CONTRACT_TEST=1 "$installer_shell" "$installer" args --version 2>&1) || status=$?
  if [[ "$status" -eq 2 && "$output" == *"--version requires a value"* ]]; then
    echo "[installer][OK]   a flag missing its value is rejected"
  else
    echo "[installer][FAIL] valueless flag not rejected status=$status output=${output:-<empty>}"
    FAILURES=$((FAILURES + 1))
  fi

  # --- disk-space floor -----------------------------------------------------
  if FSFS_INSTALL_CONTRACT_TEST=1 NO_COLOR=1 "$installer_shell" "$installer" \
      disk-floor "$work" 0 "test area" >/dev/null 2>&1; then
    echo "[installer][OK]   a satisfied disk floor admits the install"
  else
    echo "[installer][FAIL] satisfied disk floor rejected"
    FAILURES=$((FAILURES + 1))
  fi

  status=0
  output=$(FSFS_INSTALL_CONTRACT_TEST=1 NO_COLOR=1 "$installer_shell" "$installer" \
    disk-floor "$work" 999999999 "test area" 2>&1) || status=$?
  if [[ "$status" -ne 0 && "$output" == *"install.preflight.disk_space_low"* ]]; then
    echo "[installer][OK]   an unmet disk floor emits install.preflight.disk_space_low"
  else
    echo "[installer][FAIL] disk floor reason code missing status=$status output=${output:-<empty>}"
    FAILURES=$((FAILURES + 1))
  fi

  # --- destination writability ---------------------------------------------
  if FSFS_INSTALL_CONTRACT_TEST=1 NO_COLOR=1 "$installer_shell" "$installer" \
      dest-writable "$work/new/nested" >/dev/null 2>&1; then
    echo "[installer][OK]   a creatable destination under a writable ancestor is admitted"
  else
    echo "[installer][FAIL] creatable destination rejected"
    FAILURES=$((FAILURES + 1))
  fi

  mkdir -p "$work/readonly"
  chmod 500 "$work/readonly"
  if [ -w "$work/readonly" ]; then
    echo "[installer][SKIP] running as a user that ignores directory write bits"
  else
    status=0
    output=$(FSFS_INSTALL_CONTRACT_TEST=1 NO_COLOR=1 "$installer_shell" "$installer" \
      dest-writable "$work/readonly/bin" 2>&1) || status=$?
    if [[ "$status" -ne 0 && "$output" == *"install.preflight.dest_unwritable"* ]]; then
      echo "[installer][OK]   an unwritable destination fails preflight before any replacement"
    else
      echo "[installer][FAIL] unwritable destination admitted status=$status output=${output:-<empty>}"
      FAILURES=$((FAILURES + 1))
    fi
  fi
  chmod 700 "$work/readonly"

  # --- existing-install detection -------------------------------------------
  local incumbent="$work/incumbent/fsfs"
  mkdir -p "$work/incumbent"
  installer_write_stub "$incumbent" "1.0.0"
  installer_write_stub "$work/incumbent/fsfs-prerelease" "1.0.0-rc.1"

  local detected probe probe_path probe_version probe_expected
  for probe in \
    "$work/incumbent/absent v1.0.0 fresh" \
    "$incumbent v1.0.0 same-version" \
    "$incumbent v1.0 different-version" \
    "$incumbent v0.0 different-version" \
    "$incumbent v1.0.0-rc.1 different-version" \
    "$work/incumbent/fsfs-prerelease v1.0.0 different-version" \
    "$incumbent v2.0.0 different-version"; do
    read -r probe_path probe_version probe_expected <<<"$probe"
    detected=$(FSFS_INSTALL_CONTRACT_TEST=1 "$installer_shell" "$installer" \
      existing-install "$probe_path" "$probe_version" 2>/dev/null || true)
    if [[ "$detected" == "$probe_expected" ]]; then
      echo "[installer][OK]   existing-install detection: $probe_expected"
    else
      echo "[installer][FAIL] existing-install expected=$probe_expected actual=${detected:-<error>}"
      FAILURES=$((FAILURES + 1))
    fi
  done

  # --- offline preconditions ------------------------------------------------
  local offline_case offline_expect o_off o_ver o_src o_url o_sum
  for offline_case in \
    "1|||||offline_version_required" \
    "1|v1.0.0|1|/tmp/a.tar.gz|abc|offline_source_unavailable" \
    "1|v1.0.0|0|https://example.invalid/a.tar.gz|abc|offline_artifact_required" \
    "1|v1.0.0|0|/tmp/a.tar.gz||offline_checksum_required"; do
    IFS='|' read -r o_off o_ver o_src o_url o_sum offline_expect <<<"$offline_case"
    status=0
    output=$(FSFS_INSTALL_CONTRACT_TEST=1 NO_COLOR=1 "$installer_shell" "$installer" \
      offline-preconditions "$o_off" "$o_ver" "$o_src" "$o_url" "$o_sum" 2>&1) || status=$?
    if [[ "$status" -ne 0 && "$output" == *"install.preflight.$offline_expect"* ]]; then
      echo "[installer][OK]   offline gate: $offline_expect"
    else
      echo "[installer][FAIL] offline gate $offline_expect status=$status output=${output:-<empty>}"
      FAILURES=$((FAILURES + 1))
    fi
  done

  if FSFS_INSTALL_CONTRACT_TEST=1 NO_COLOR=1 "$installer_shell" "$installer" \
      offline-preconditions 1 v1.0.0 0 /tmp/a.tar.gz "$(printf 'a%.0s' {1..64})" >/dev/null 2>&1; then
    echo "[installer][OK]   complete offline inputs are admitted"
  else
    echo "[installer][FAIL] complete offline inputs rejected"
    FAILURES=$((FAILURES + 1))
  fi

  # --- error stream ---------------------------------------------------------
  local err_stdout err_stderr
  err_stdout=$(FSFS_INSTALL_CONTRACT_TEST=1 "$installer_shell" "$installer" output-mode 0 2>"$work/stderr.log")
  err_stderr=$(cat "$work/stderr.log")
  if [[ "$err_stdout" != *"error-output"* ]] \
    && [[ "$err_stderr" == *"error-output"* ]] \
    && [[ "$err_stdout" == *"info-output"* ]]; then
    echo "[installer][OK]   errors go to stderr while routine output stays on stdout"
  else
    echo "[installer][FAIL] error stream contract violated stdout=${err_stdout:-<empty>} stderr=${err_stderr:-<empty>}"
    FAILURES=$((FAILURES + 1))
  fi

  rm -rf "$work"
}

# Writes a dependency-free stand-in for the fsfs binary. The stub honors the
# same subcommands the installer drives and lets each case script the outcome
# of model provisioning without a network or a real model cache.
installer_file_digest() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -- "$1" | awk '{print $1}'
  else
    shasum -a 256 -- "$1" | awk '{print $1}'
  fi
}

# Instrument the external verifier boundary without a release private key.
# This fixture validates argv, the pinned key and sidecar identity; it is not
# cryptographic evidence. Release qualification must also use real Minisign.
installer_write_verifier_stub() {
  local path="$1" public_key
  public_key=$(sed -n '2p' "$ROOT_DIR/minisign.pub")
  cat >"$path" <<STUB
#!/bin/sh
[ "\$#" -eq 7 ] || exit 90
[ "\$1" = -V ] && [ "\$2" = -m ] && [ "\$4" = -x ] && [ "\$6" = -P ] || exit 91
[ -s "\$3" ] && [ "\$5" = "\$3.minisig" ] || exit 92
[ "\$7" = "$public_key" ] || exit 93
[ "\$(cat "\$5")" = fixture-signature ] || exit 94
if [ -n "\${FSFS_TEST_MINISIGN_LOG:-}" ]; then
  printf '%s\n' verifier-called >>"\$FSFS_TEST_MINISIGN_LOG"
fi
exit "\${FSFS_TEST_MINISIGN_STATUS:-0}"
STUB
  chmod 0755 "$path"
}

installer_write_stub() {
  local path="$1" version="$2"
  cat >"$path" <<STUB
#!/bin/sh
if [ -n "\${FSFS_STUB_EXECUTIONS:-}" ]; then
  printf '%s\n' "\$0" >>"\$FSFS_STUB_EXECUTIONS"
fi
if [ "\${FSFS_STUB_REQUIRE_OWNER:-0}" = 1 ] && [ ! -O "\$0" ]; then
  exit 76
fi
case "\${1:-}" in
  version|--version)
    # Lets a case fail post-install validation only: the staged copy still
    # verifies, the copy running from the destination does not.
    if [ -n "\${FSFS_STUB_FAIL_FROM_DEST:-}" ]; then
      case "\$0" in
        *"\${FSFS_STUB_FAIL_FROM_DEST}"*) exit 1 ;;
      esac
    fi
    printf 'fsfs $version (frankensearch $version)\n'
    ;;
  help) echo 'download-models --verify-loader' ;;
  download-models)
    # GH#70: exercise the environment received by the staged executable, not
    # the installer's own shell. Keep fixture credentials out of its output.
    if [ -n "\${FSFS_STUB_PROXY_ENV:-}" ]; then
      for proxy_name in http_proxy HTTP_PROXY https_proxy HTTPS_PROXY all_proxy ALL_PROXY no_proxy NO_PROXY; do
        if [ "\$FSFS_STUB_PROXY_ENV" = unset ]; then
          if printenv "\$proxy_name" >/dev/null 2>&1; then exit 75; fi
        else
          proxy_value=\$(printenv "\$proxy_name") || exit 75
          if [ "\$FSFS_STUB_PROXY_ENV" = empty ]; then
            expected_proxy_value=""
          else
            case "\$proxy_name" in
              no_proxy|NO_PROXY) expected_proxy_value=" .internal.example, localhost " ;;
              all_proxy|ALL_PROXY) expected_proxy_value="socks5h://\$proxy_name:fixture-secret@127.0.0.1:9" ;;
              *) expected_proxy_value="http://\$proxy_name:fixture-secret@127.0.0.1:9" ;;
            esac
          fi
          [ "\$proxy_value" = "\$expected_proxy_value" ] || exit 75
        fi
      done
    fi
    if [ -n "\${FSFS_STUB_MODEL_CALLS:-}" ]; then
      printf '%s\n' "\$*" >>"\$FSFS_STUB_MODEL_CALLS"
    fi
    case "\${2:-}" in
      potion-multilingual-128m|all-minilm-l6-v2) ;;
      *) exit 72 ;;
    esac
    if [ "\${3:-}" = "--verify-loader" ]; then
      [ "\${4:-}" = "--offline" ] || exit 74
      if [ "\${FSFS_STUB_FAIL_MODEL:-}" = "\${2:-}" ]; then exit 74; fi
      exit "\${FSFS_STUB_VERIFY_STATUS:-0}"
    fi
    exit "\${FSFS_STUB_DOWNLOAD_STATUS:-0}"
    ;;
  *) exit 0 ;;
esac
STUB
  chmod 0755 "$path"
}

# Drives the real top-level installer end to end with no network: a local
# artifact plus an explicit checksum. This exercises checksum verification,
# staged model provisioning, and destination replacement on the production path.
check_installer_offline_e2e() {
  local installer="$ROOT_DIR/install.sh"
  local installer_shell="${FSFS_INSTALL_TEST_BASH:-bash}"
  local work archive dest status output digest

  echo "[installer] exercising the offline end-to-end install lifecycle"
  work=$(mktemp -d)
  dest="$work/bin"
  mkdir -p "$work/stage" "$dest"

  installer_write_stub "$work/stage/fsfs" "9.9.9"
  archive="$work/fsfs-9.9.9-local.tar.gz"
  # Real release archives retain the builder's uid/gid. Those may be unmapped
  # for container root; the staged binary must belong to the installing user.
  python3 - "$work/stage/fsfs" "$archive" <<'PY'
import sys
import tarfile

with tarfile.open(sys.argv[2], "w:gz") as archive:
    info = archive.gettarinfo(sys.argv[1], arcname="fsfs")
    info.uid = 1000
    info.gid = 1000
    info.uname = ""
    info.gname = ""
    with open(sys.argv[1], "rb") as binary:
        archive.addfile(info, binary)
PY

  digest=$(installer_file_digest "$archive")
  local staged_digest
  staged_digest=$(installer_file_digest "$work/stage/fsfs")

  local -a base_cmd=(
    env NO_COLOR=1 FSFS_STUB_DOWNLOAD_STATUS=73 FSFS_STUB_REQUIRE_OWNER=1 "FSFS_INSTALL_LOCK_FILE=$work/install.lock"
    "$installer_shell" "$installer"
    --offline --version v9.9.9 --artifact-url "$archive" --checksum "$digest" --dest "$dest"
  )

  # 1. Offline installs verify the cache without calling the download route,
  # which this fixture deliberately makes fail with status 73.
  status=0
  output=$("${base_cmd[@]}" 2>&1) || status=$?
  if [[ "$status" -eq 0 && -x "$dest/fsfs" ]] && "$dest/fsfs" version | grep -q '9\.9\.9'; then
    echo "[installer][OK]   offline artifact install ignores builder ownership and completes without network access"
  else
    echo "[installer][FAIL] offline install status=$status output=${output:-<empty>}"
    FAILURES=$((FAILURES + 1))
  fi

  # 2. A version cannot distinguish full from lite. An ordinary same-version
  # install must replace the incumbent with the verified requested artifact.
  # The marker distinguishes replacement from the former silent no-op.
  local before_digest after_digest
  printf '# installed-marker\n' >>"$dest/fsfs"
  before_digest=$(installer_file_digest "$dest/fsfs")
  status=0
  output=$("${base_cmd[@]}" 2>&1) || status=$?
  after_digest=$(installer_file_digest "$dest/fsfs")
  if [[ "$status" -eq 0 && "$after_digest" == "$staged_digest" && "$before_digest" != "$after_digest" ]]; then
    echo "[installer][OK]   same-version install replaces the incumbent with the requested artifact"
  else
    echo "[installer][FAIL] same-version replacement failed status=$status output=${output:-<empty>}"
    FAILURES=$((FAILURES + 1))
  fi

  # 3. --force reinstalls the same version, restoring the archive's bytes.
  printf '# installed-marker\n' >>"$dest/fsfs"
  before_digest=$(installer_file_digest "$dest/fsfs")
  status=0
  output=$("${base_cmd[@]}" --force 2>&1) || status=$?
  after_digest=$(installer_file_digest "$dest/fsfs")
  if [[ "$status" -eq 0 && "$after_digest" == "$staged_digest" && "$after_digest" != "$before_digest" ]]; then
    echo "[installer][OK]   --force reinstalls an already-present version"
  else
    echo "[installer][FAIL] --force did not reinstall status=$status output=${output:-<empty>}"
    FAILURES=$((FAILURES + 1))
  fi

  # 4. A corrupt checksum must abort without replacing the incumbent.
  before_digest=$(installer_file_digest "$dest/fsfs")
  status=0
  output=$(env NO_COLOR=1 "FSFS_INSTALL_LOCK_FILE=$work/install.lock" \
    "$installer_shell" "$installer" --offline --version v9.9.9 \
    --artifact-url "$archive" --checksum "$(printf '0%.0s' {1..64})" --dest "$dest" 2>&1) || status=$?
  after_digest=$(installer_file_digest "$dest/fsfs")
  if [[ "$status" -ne 0 && "$output" == *"Checksum mismatch"* && "$before_digest" == "$after_digest" ]]; then
    echo "[installer][OK]   a same-version checksum mismatch preserves the incumbent"
  else
    echo "[installer][FAIL] same-version checksum gate failed status=$status output=${output:-<empty>}"
    FAILURES=$((FAILURES + 1))
  fi

  installer_write_stub "$dest/fsfs" "1.0.0"
  before_digest=$(installer_file_digest "$dest/fsfs")
  status=0
  output=$(env NO_COLOR=1 "FSFS_INSTALL_LOCK_FILE=$work/install.lock" \
    "$installer_shell" "$installer" --offline --version v9.9.9 \
    --artifact-url "$archive" --checksum "$(printf '0%.0s' {1..64})" --dest "$dest" 2>&1) || status=$?
  after_digest=$(installer_file_digest "$dest/fsfs")
  if [[ "$status" -ne 0 && "$output" == *"Checksum mismatch"* && "$before_digest" == "$after_digest" ]] \
    && "$dest/fsfs" version | grep -q '1\.0\.0'; then
    echo "[installer][OK]   a checksum mismatch preserves the previous installation"
  else
    echo "[installer][FAIL] checksum mismatch damaged the incumbent status=$status output=${output:-<empty>}"
    FAILURES=$((FAILURES + 1))
  fi

  # 5. Failed model verification must abort without replacing the incumbent.
  status=0
  output=$(env NO_COLOR=1 FSFS_STUB_VERIFY_STATUS=1 "FSFS_INSTALL_LOCK_FILE=$work/install.lock" \
    "${base_cmd[@]:1}" 2>&1) || status=$?
  after_digest=$(installer_file_digest "$dest/fsfs")
  if [[ "$status" -ne 0 && "$output" == *"Semantic model verification failed"* \
    && "$before_digest" == "$after_digest" ]] && "$dest/fsfs" version | grep -q '1\.0\.0'; then
    echo "[installer][OK]   failed semantic model verification preserves the previous installation"
  else
    echo "[installer][FAIL] model verification failure damaged the incumbent status=$status output=${output:-<empty>}"
    FAILURES=$((FAILURES + 1))
  fi

  # 6. The quality model is required even when the fast model verifies.
  status=0
  output=$(env NO_COLOR=1 FSFS_STUB_FAIL_MODEL=all-minilm-l6-v2 "FSFS_INSTALL_LOCK_FILE=$work/install.lock" \
    "${base_cmd[@]:1}" 2>&1) || status=$?
  after_digest=$(installer_file_digest "$dest/fsfs")
  if [[ "$status" -ne 0 && "$output" == *"Semantic model verification failed for all-minilm-l6-v2"* \
    && "$before_digest" == "$after_digest" ]]; then
    echo "[installer][OK]   missing quality model preserves the incumbent after fast-model verification"
  else
    echo "[installer][FAIL] quality model verification gate failed status=$status output=${output:-<empty>}"
    FAILURES=$((FAILURES + 1))
  fi

  # 7. Offline without an explicit checksum is refused before any staging.
  status=0
  output=$(env NO_COLOR=1 "FSFS_INSTALL_LOCK_FILE=$work/install.lock" \
    "$installer_shell" "$installer" --offline --version v9.9.9 \
    --artifact-url "$archive" --dest "$dest" 2>&1) || status=$?
  if [[ "$status" -ne 0 && "$output" == *"install.preflight.offline_checksum_required"* ]] \
    && "$dest/fsfs" version | grep -q '1\.0\.0'; then
    echo "[installer][OK]   offline install without a checksum fails closed"
  else
    echo "[installer][FAIL] offline checksum gate status=$status output=${output:-<empty>}"
    FAILURES=$((FAILURES + 1))
  fi

  # Artifact URLs must be rejected before even calling the network downloader.
  local scheme curl_marker
  mkdir "$work/no-network"
  cat >"$work/no-network/curl" <<'SH'
#!/bin/sh
printf 'curl called\n' >>"$FSFS_TEST_CURL_MARKER"
exit 97
SH
  chmod +x "$work/no-network/curl"
  for scheme in gopher HTTPS; do
    curl_marker="$work/curl-$scheme.log"
    status=0
    output=$(env "PATH=$work/no-network:$PATH" "FSFS_TEST_CURL_MARKER=$curl_marker" \
      "${base_cmd[@]:1}" --artifact-url "$scheme://127.0.0.1:9/archive.tar.gz" 2>&1) || status=$?
    after_digest=$(installer_file_digest "$dest/fsfs")
    if [[ "$status" -ne 0 && "$output" == *"install.preflight.offline_artifact_required"* \
      && ! -e "$curl_marker" && "$before_digest" == "$after_digest" ]]; then
      echo "[installer][OK]   offline $scheme artifact refused before curl or replacement"
    else
      echo "[installer][FAIL] offline $scheme artifact status=$status output=${output:-<empty>}"
      FAILURES=$((FAILURES + 1))
    fi
  done

  # Simulate an unavailable release with a reachable source route. An
  # explicitly selected archive, digest or manifest must never start a build.
  local source_marker="$work/source-build.log" fallback_case expected_reason source_floor
  mkdir "$work/fallback-stage"
  local -a selectors
  cat >"$work/no-network/git" <<'SH'
#!/bin/sh
[ "$1" = clone ] || exit 99
echo clone >>"$FSFS_TEST_SOURCE_MARKER"
exit 98
SH
  chmod +x "$work/no-network/git"
  for fallback_case in local-archive checksum manifest explicit-source disk-floor unpinned; do
    selectors=()
    expected_reason=install.preflight.archive_required
    source_floor=1
    case "$fallback_case" in
      local-archive) selectors=(--artifact-url "$work/missing.tar.gz") ;;
      checksum) selectors=(--checksum "$digest") ;;
      manifest) selectors=(--checksum-url https://example.invalid/checksums) ;;
      explicit-source) selectors=(--from-source --checksum "$digest") ;;
      disk-floor)
        source_floor=9999999999
        expected_reason="install.preflight.disk_space_low: source build staging area ($work/fallback-stage/"
        ;;
      unpinned) expected_reason="" ;;
    esac
    status=0
    output=$(env "PATH=$work/no-network:$PATH" "TMPDIR=$work/fallback-stage" RUSTUP_INIT_SKIP=1 NO_COLOR=1 \
      "FSFS_TEST_CURL_MARKER=$work/download-attempts" "FSFS_TEST_SOURCE_MARKER=$source_marker" \
      FSFS_INSTALL_MIN_STAGE_ARTIFACT_MB=1 "FSFS_INSTALL_MIN_STAGE_SOURCE_MB=$source_floor" \
      "FSFS_INSTALL_LOCK_FILE=$work/install.lock" "$installer_shell" "$installer" \
      --version v9.9.9 --lite --dest "$dest" ${selectors[@]+"${selectors[@]}"} 2>&1) || status=$?
    after_digest=$(installer_file_digest "$dest/fsfs")
    if [[ "$fallback_case" == unpinned && "$status" == 98 && -s "$source_marker" \
      && "$before_digest" == "$after_digest" ]]; then
      echo "[installer][OK]   an ordinary missing release still reaches its source fallback"
    elif [[ -n "$expected_reason" && "$status" -ne 0 && "$output" == *"$expected_reason"* \
      && ! -e "$source_marker" && "$before_digest" == "$after_digest" ]]; then
      echo "[installer][OK]   $fallback_case refuses source build and preserves incumbent"
    else
      echo "[installer][FAIL] source admission $fallback_case status=$status output=$output"
      FAILURES=$((FAILURES + 1))
    fi
  done

  # 8. The regular path still provisions both selected models before replacing
  # the incumbent. Local archive and model-command fixtures keep this offline.
  status=0
  output=$(env NO_COLOR=1 "FSFS_INSTALL_LOCK_FILE=$work/install.lock" \
    "$installer_shell" "$installer" --version v9.9.9 --artifact-url "$archive" \
    --checksum "$digest" --dest "$dest" 2>&1) || status=$?
  after_digest=$(installer_file_digest "$dest/fsfs")
  if [[ "$status" -eq 0 && "$after_digest" == "$staged_digest" ]]; then
    echo "[installer][OK]   regular installation provisions and verifies the default models"
  else
    echo "[installer][FAIL] regular model provisioning failed status=$status output=${output:-<empty>}"
    FAILURES=$((FAILURES + 1))
  fi

  before_digest=$(installer_file_digest "$dest/fsfs")
  status=0
  output=$(env NO_COLOR=1 FSFS_STUB_DOWNLOAD_STATUS=73 "FSFS_INSTALL_LOCK_FILE=$work/install.lock" \
    "$installer_shell" "$installer" --version v9.9.9 --artifact-url "$archive" \
    --checksum "$digest" --dest "$dest" 2>&1) || status=$?
  after_digest=$(installer_file_digest "$dest/fsfs")
  if [[ "$status" -ne 0 && "$output" == *"Semantic model provisioning failed"* && "$before_digest" == "$after_digest" ]]; then
    echo "[installer][OK]   regular model download failure preserves the same-version incumbent"
  else
    echo "[installer][FAIL] regular download failure gate failed status=$status output=${output:-<empty>}"
    FAILURES=$((FAILURES + 1))
  fi

  # GH#70: use the real installer and staged executable to prove it forwards
  # all proxy spellings unchanged. The local archive keeps this independent
  # of external DNS, a real proxy, release hosting, and downloaded models.
  # Rust transport tests separately prove those settings route real requests.
  local proxy_case proxy_name proxy_value proxy_calls expected_calls actual_calls
  local -a proxy_env
  for proxy_case in populated unset empty offline; do
    proxy_calls="$work/model-calls-$proxy_case.log"
    proxy_env=(
      env -u http_proxy -u HTTP_PROXY -u https_proxy -u HTTPS_PROXY
      -u all_proxy -u ALL_PROXY -u no_proxy -u NO_PROXY
      NO_COLOR=1 "FSFS_INSTALL_LOCK_FILE=$work/install.lock"
      "FSFS_STUB_PROXY_ENV=$proxy_case" "FSFS_STUB_MODEL_CALLS=$proxy_calls"
    )
    expected_calls=$'download-models potion-multilingual-128m\ndownload-models potion-multilingual-128m --verify-loader --offline\ndownload-models all-minilm-l6-v2\ndownload-models all-minilm-l6-v2 --verify-loader --offline'
    if [[ "$proxy_case" == offline ]]; then
      proxy_env+=(FSFS_STUB_DOWNLOAD_STATUS=73)
      expected_calls=$'download-models potion-multilingual-128m --verify-loader --offline\ndownload-models all-minilm-l6-v2 --verify-loader --offline'
    fi
    if [[ "$proxy_case" != unset ]]; then
      for proxy_name in http_proxy HTTP_PROXY https_proxy HTTPS_PROXY all_proxy ALL_PROXY no_proxy NO_PROXY; do
        if [[ "$proxy_case" == empty ]]; then
          proxy_value=""
        else
          case "$proxy_name" in
            no_proxy|NO_PROXY) proxy_value=" .internal.example, localhost " ;;
            all_proxy|ALL_PROXY) proxy_value="socks5h://$proxy_name:fixture-secret@127.0.0.1:9" ;;
            *) proxy_value="http://$proxy_name:fixture-secret@127.0.0.1:9" ;;
          esac
        fi
        proxy_env+=("$proxy_name=$proxy_value")
      done
    fi
    proxy_env+=("$installer_shell" "$installer" --version v9.9.9
      --artifact-url "$archive" --checksum "$digest" --dest "$dest")
    if [[ "$proxy_case" == offline ]]; then proxy_env+=(--offline); fi
    status=0
    output=$("${proxy_env[@]}" 2>&1) || status=$?
    actual_calls=""
    if [[ -f "$proxy_calls" ]]; then actual_calls=$(cat "$proxy_calls"); fi
    after_digest=$(installer_file_digest "$dest/fsfs")
    if [[ "$status" -eq 0 && "$after_digest" == "$staged_digest" \
      && "$actual_calls" == "$expected_calls" && "$output" != *fixture-secret* ]]; then
      echo "[installer][OK]   proxy environment=$proxy_case preserves exact child environment and model-command order"
    else
      # Avoid including potentially credential-bearing output on failure.
      echo "[installer][FAIL] proxy environment=$proxy_case failed preservation, command-order, or redaction contract (status=$status)"
      FAILURES=$((FAILURES + 1))
    fi
  done

  rm -rf "$work"
}

# Intel macOS cannot load the pinned ONNX Runtime distribution. Prove the real
# native top-level default path rejects before replacement, while the workflow
# separately builds and installs the explicitly requested lite profile.
check_installer_unsupported_native_e2e() {
  local installer="$ROOT_DIR/install.sh"
  local installer_shell="${FSFS_INSTALL_TEST_BASH:-bash}"
  local native_os native_arch work archive dest digest status output before_digest after_digest

  native_os=$(uname -s)
  native_arch=$(uname -m)
  echo "[installer] exercising native unsupported-semantic preservation"
  if [[ "$native_os" != "Darwin" || "$native_arch" != "x86_64" ]]; then
    echo "[installer][FAIL] explicit-lite native proof requires Darwin x86_64, got $native_os $native_arch"
    FAILURES=$((FAILURES + 1))
    return
  fi

  work=$(mktemp -d)
  dest="$work/bin"
  mkdir -p "$work/stage" "$dest"
  installer_write_stub "$work/stage/fsfs" "9.9.9"
  installer_write_stub "$dest/fsfs" "1.0.0"
  archive="$work/fsfs-9.9.9-local.tar.gz"
  tar -czf "$archive" -C "$work/stage" fsfs
  digest=$(installer_file_digest "$archive")
  before_digest=$(installer_file_digest "$dest/fsfs")

  status=0
  output=$(env NO_COLOR=1 "FSFS_INSTALL_LOCK_FILE=$work/install.lock" \
    "$installer_shell" "$installer" --offline --version v9.9.9 \
    --artifact-url "$archive" --checksum "$digest" --dest "$dest" 2>&1) || status=$?
  after_digest=$(installer_file_digest "$dest/fsfs")
  if [[ "$status" -eq 78 \
    && "$output" == *"unsupported_platform"* \
    && "$output" == *"--lite"* \
    && "$before_digest" == "$after_digest" ]] \
    && "$dest/fsfs" version | grep -q '1\.0\.0'; then
    echo "[installer][OK]   native Intel macOS default rejects actionably before incumbent replacement"
  else
    echo "[installer][FAIL] native unsupported default status=$status output=${output:-<empty>}"
    FAILURES=$((FAILURES + 1))
  fi
}

# Contract "Integrity and Signature Policy" + "Upgrade UX Expectations": every
# required reason code that the installer owns must have a real emitter.
check_installer_release_policy() {
  local installer="$ROOT_DIR/install.sh"
  local installer_shell="${FSFS_INSTALL_TEST_BASH:-bash}"
  local work status output archive

  echo "[installer] exercising signature policy, upgrade paths, and rollback"
  work=$(mktemp -d)
  archive="$work/fsfs-1.0.0-local.tar.gz"
  printf 'archive-bytes\n' >"$archive"

  # --- release.package.checksum_failed ---------------------------------------
  status=0
  output=$(FSFS_INSTALL_CONTRACT_TEST=1 NO_COLOR=1 "$installer_shell" "$installer" \
    checksum "$archive" "$(printf '0%.0s' {1..64})" 2>&1) || status=$?
  if [[ "$status" -ne 0 && "$output" == *"release.package.checksum_failed"* ]]; then
    echo "[installer][OK]   a checksum mismatch emits release.package.checksum_failed"
  else
    echo "[installer][FAIL] checksum reason code missing status=$status output=${output:-<empty>}"
    FAILURES=$((FAILURES + 1))
  fi

  # --- install.verify.signature_missing --------------------------------------
  status=0
  output=$(FSFS_INSTALL_CONTRACT_TEST=1 NO_COLOR=1 "$installer_shell" "$installer" \
    signature "$archive" 2>&1) || status=$?
  if [[ "$status" -ne 0 && "$output" == *"install.verify.signature_missing"* ]]; then
    echo "[installer][OK]   an explicitly requested signature check rejects an unsigned archive"
  else
    echo "[installer][FAIL] missing signature not reported status=$status output=${output:-<empty>}"
    FAILURES=$((FAILURES + 1))
  fi

  printf 'signature\n' >"$archive.sig"
  printf 'certificate\n' >"$archive.pem"

  # Unshipped Cosign sidecars cannot substitute for the established trust root.
  status=0
  output=$(env NO_COLOR=1 \
    FSFS_INSTALL_CONTRACT_TEST=1 "$installer_shell" "$installer" signature "$archive" 2>&1) || status=$?
  if [[ "$status" -ne 0 && "$output" == *"install.verify.signature_missing"* ]]; then
    echo "[installer][OK]   Cosign sidecars cannot bypass the Minisign requirement"
  else
    echo "[installer][FAIL] untrusted signature fallback status=$status output=${output:-<empty>}"
    FAILURES=$((FAILURES + 1))
  fi

  : >"$archive.minisig"
  status=0
  output=$(env NO_COLOR=1 FSFS_INSTALL_CONTRACT_TEST=1 \
    "$installer_shell" "$installer" signature "$archive" 2>&1) || status=$?
  if [[ "$status" -ne 0 && "$output" == *"install.verify.signature_missing"* ]]; then
    echo "[installer][OK]   an empty signature fails closed"
  else
    echo "[installer][FAIL] empty signature status=$status output=${output:-<empty>}"
    FAILURES=$((FAILURES + 1))
  fi
  printf 'fixture-signature\n' >"$archive.minisig"

  # A signature with no verifier cannot satisfy an explicit --verify request.
  status=0
  output=$(env FSFS_INSTALL_MINISIGN=fsfs-verifier-that-does-not-exist NO_COLOR=1 \
    FSFS_INSTALL_CONTRACT_TEST=1 "$installer_shell" "$installer" signature "$archive" 2>&1) || status=$?
  if [[ "$status" -ne 0 && "$output" == *"install.verify.signature_unverifiable"* ]]; then
    echo "[installer][OK]   a missing Minisign verifier fails closed"
  else
    echo "[installer][FAIL] absent verifier not reported status=$status output=${output:-<empty>}"
    FAILURES=$((FAILURES + 1))
  fi

  # --- signature verification failure MUST abort -----------------------------
  local fake_bin="$work/fakebin"
  mkdir -p "$fake_bin"
  installer_write_verifier_stub "$fake_bin/minisign"
  status=0
  output=$(env "FSFS_INSTALL_MINISIGN=$fake_bin/minisign" FSFS_TEST_MINISIGN_STATUS=1 \
    NO_COLOR=1 FSFS_INSTALL_CONTRACT_TEST=1 \
    "$installer_shell" "$installer" signature "$archive" 2>&1) || status=$?
  if [[ "$status" -ne 0 && "$output" == *"install.verify.signature_invalid"* ]]; then
    echo "[installer][OK]   a failing signature aborts before the destination is replaced"
  else
    echo "[installer][FAIL] invalid signature admitted status=$status output=${output:-<empty>}"
    FAILURES=$((FAILURES + 1))
  fi

  status=0
  output=$(env "FSFS_INSTALL_MINISIGN=$fake_bin/minisign" FSFS_RELEASE_MINISIGN_PUBKEY=untrusted-environment-key \
    "FSFS_TEST_MINISIGN_LOG=$work/verifier.log" NO_COLOR=1 FSFS_INSTALL_CONTRACT_TEST=1 \
    "$installer_shell" "$installer" signature "$archive" 2>&1) || status=$?
  if [[ "$status" -eq 0 && "$output" == *"Signature verified"* \
    && "$(cat "$work/verifier.log")" == verifier-called ]]; then
    echo "[installer][OK]   verifier wiring uses the repository key and exact archive/sidecar arguments"
  else
    echo "[installer][FAIL] pinned-key verifier wiring failed status=$status output=${output:-<empty>}"
    FAILURES=$((FAILURES + 1))
  fi

  # --- upgrade path classification -------------------------------------------
  local path_case installed target expected actual
  while IFS='|' read -r installed target expected; do
    [ -n "$expected" ] || continue
    actual=$(FSFS_INSTALL_CONTRACT_TEST=1 "$installer_shell" "$installer" \
      upgrade-path "$installed" "$target" 2>/dev/null || true)
    if [[ "$actual" == "$expected" ]]; then
      echo "[installer][OK]   upgrade path '${installed:-<none>}' -> $target = $expected"
    else
      echo "[installer][FAIL] upgrade path '${installed:-<none>}' -> $target expected=$expected actual=${actual:-<error>}"
      FAILURES=$((FAILURES + 1))
    fi
  done <<'PATHS'
|v1.4.0|fresh
fsfs 1.4.0|v1.4.0|same
fsfs 1.3.0|v1.4.0|upgrade
fsfs 1.2.0|v1.4.0|upgrade
fsfs 2.0.0|v1.4.0|downgrade
fsfs 1.4.1|v1.4.0|downgrade
fsfs dev|v1.4.0|unknown
PATHS

  # --- rollback --------------------------------------------------------------
  local backup="$work/backup-bin" live="$work/live-bin"
  printf 'previous\n' >"$backup"
  printf 'broken\n' >"$live"
  chmod 0755 "$backup" "$live"
  status=0
  output=$(FSFS_INSTALL_CONTRACT_TEST=1 NO_COLOR=1 "$installer_shell" "$installer" \
    rollback "$backup" "$live" "post-install validation failed" 2>&1) || status=$?
  if [[ "$status" -eq 0 && "$output" == *"upgrade.apply.rollback_triggered"* ]] \
    && [[ "$(cat "$live")" == "previous" ]]; then
    echo "[installer][OK]   rollback restores the previous binary and emits upgrade.apply.rollback_triggered"
  else
    echo "[installer][FAIL] rollback did not restore status=$status output=${output:-<empty>}"
    FAILURES=$((FAILURES + 1))
  fi

  status=0
  output=$(FSFS_INSTALL_CONTRACT_TEST=1 NO_COLOR=1 "$installer_shell" "$installer" \
    rollback "$work/absent-backup" "$live" "post-install validation failed" 2>&1) || status=$?
  if [[ "$status" -ne 0 && "$output" == *"upgrade.apply.rollback_triggered"* \
    && "$output" == *"no previous"* ]]; then
    echo "[installer][OK]   a fresh install with nothing to restore still reports the rollback outcome"
  else
    echo "[installer][FAIL] absent-backup rollback status=$status output=${output:-<empty>}"
    FAILURES=$((FAILURES + 1))
  fi

  rm -rf "$work"
}

# End-to-end proof on the production path that a failed post-install check and a
# rejected downgrade both leave the operator with a working incumbent.
check_installer_rollback_e2e() {
  local installer="$ROOT_DIR/install.sh"
  local installer_shell="${FSFS_INSTALL_TEST_BASH:-bash}"
  local work dest archive digest status output incumbent_digest

  echo "[installer] exercising post-install rollback and downgrade refusal"
  work=$(mktemp -d)
  dest="$work/bin"
  mkdir -p "$work/stage" "$dest"

  installer_write_stub "$work/stage/fsfs" "9.9.9"
  archive="$work/fsfs-9.9.9-local.tar.gz"
  tar -czf "$archive" -C "$work/stage" fsfs
  digest=$(installer_file_digest "$archive")

  # An incumbent that works, reporting an older version.
  installer_write_stub "$dest/fsfs" "1.0.0"
  incumbent_digest=$(installer_file_digest "$dest/fsfs")

  # Exercise the production staging path. Rejections must precede candidate
  # execution, and a verified fixture must still reach the install/self-test.
  # The verifier fixture proves orchestration, not cryptographic validity.
  local verifier="$work/minisign" signature_case signature_archive signature_verifier
  local signature_status expected_reason executions verifier_calls
  installer_write_verifier_stub "$verifier"
  for signature_case in missing empty invalid no-verifier; do
    signature_archive="$work/fsfs-9.9.9-$signature_case.tar.gz"
    cp "$archive" "$signature_archive"
    signature_verifier="$verifier"
    signature_status=0
    case "$signature_case" in
      missing) expected_reason=signature_missing ;;
      empty) : >"$signature_archive.minisig"; expected_reason=signature_missing ;;
      invalid)
        printf 'fixture-signature\n' >"$signature_archive.minisig"
        signature_status=1
        expected_reason=signature_invalid
        ;;
      no-verifier)
        printf 'fixture-signature\n' >"$signature_archive.minisig"
        signature_verifier=fsfs-verifier-that-does-not-exist
        expected_reason=signature_unverifiable
        ;;
    esac
    executions="$work/executions-$signature_case.log"
    verifier_calls="$work/verifier-$signature_case.log"
    status=0
    output=$(env NO_COLOR=1 "FSFS_INSTALL_LOCK_FILE=$work/install.lock" \
      "FSFS_INSTALL_MINISIGN=$signature_verifier" "FSFS_TEST_MINISIGN_STATUS=$signature_status" \
      "FSFS_TEST_MINISIGN_LOG=$verifier_calls" "FSFS_STUB_EXECUTIONS=$executions" \
      "$installer_shell" "$installer" --offline --lite --version v9.9.9 \
      --artifact-url "file://$signature_archive" --checksum "$digest" --dest "$dest" --verify --quiet 2>&1) || status=$?
    if [[ "$status" -ne 0 && "$output" == *"install.verify.$expected_reason"* ]] \
      && [[ "$(installer_file_digest "$dest/fsfs")" == "$incumbent_digest" ]] \
      && [[ -f "$executions" ]] \
      && awk -v incumbent="$dest/fsfs" '$0 != incumbent { exit 1 }' "$executions"; then
      echo "[installer][OK]   --verify $signature_case preserves incumbent before candidate execution"
    else
      echo "[installer][FAIL] --verify $signature_case status=$status output=${output:-<empty>}"
      FAILURES=$((FAILURES + 1))
    fi
  done

  # An explicit source build or unavailable archive must not silently evade
  # --verify by compiling an unauthenticated candidate instead.
  local -a unsigned_route
  for signature_case in explicit-source missing-archive; do
    unsigned_route=(--from-source)
    if [[ "$signature_case" == missing-archive ]]; then
      unsigned_route=(--artifact-url "$work/unavailable.tar.gz" --checksum "$digest")
    fi
    status=0
    output=$(env NO_COLOR=1 "FSFS_INSTALL_LOCK_FILE=$work/install.lock" \
      "$installer_shell" "$installer" --version v9.9.9 --dest "$dest" \
      --verify --quiet "${unsigned_route[@]}" 2>&1) || status=$?
    if [[ "$status" -ne 0 && "$output" == *"install.verify.signature_unverifiable"* ]] \
      && [[ "$(installer_file_digest "$dest/fsfs")" == "$incumbent_digest" ]]; then
      echo "[installer][OK]   --verify rejects $signature_case without source-build fallback"
    else
      echo "[installer][FAIL] --verify $signature_case status=$status output=${output:-<empty>}"
      FAILURES=$((FAILURES + 1))
    fi
  done

  # Candidate identity is mandatory, including without --verify. A valid
  # archive checksum does not prove that it contains the requested version.
  status=0
  output=$(env NO_COLOR=1 "FSFS_INSTALL_LOCK_FILE=$work/install.lock" \
    "$installer_shell" "$installer" --offline --lite --version v10.0.0 \
    --artifact-url "$archive" --checksum "$digest" --dest "$dest" 2>&1) || status=$?
  if [[ "$status" -ne 0 && "$output" == *"install.verify.version_mismatch"* ]] \
    && [[ "$(installer_file_digest "$dest/fsfs")" == "$incumbent_digest" ]]; then
    echo "[installer][OK]   wrong-version archive preserves incumbent without --verify"
  else
    echo "[installer][FAIL] wrong-version archive status=$status output=$output"
    FAILURES=$((FAILURES + 1))
  fi

  # A binary linked against a newer glibc fails in the dynamic loader. The
  # installer must name that cause and the static alternative (GH #62), not
  # report a version mismatch, and still preserve the incumbent.
  local glibc_stage="$work/glibc-stage" glibc_archive glibc_digest
  mkdir -p "$glibc_stage"
  cat >"$glibc_stage/fsfs" <<'GLIBC_STUB'
#!/bin/sh
printf '%s\n' "$0: /lib/x86_64-linux-gnu/libc.so.6: version \`GLIBC_2.38' not found (required by $0)" >&2
printf '%s\n' "$0: /lib/x86_64-linux-gnu/libm.so.6: version \`GLIBC_2.99' not found (required by $0)" >&2
exit 1
GLIBC_STUB
  chmod 0755 "$glibc_stage/fsfs"
  glibc_archive="$work/fsfs-9.9.9-glibc.tar.gz"
  tar -czf "$glibc_archive" -C "$glibc_stage" fsfs
  glibc_digest=$(installer_file_digest "$glibc_archive")
  status=0
  output=$(env NO_COLOR=1 "FSFS_INSTALL_LOCK_FILE=$work/install.lock" \
    "$installer_shell" "$installer" --offline --lite --version v9.9.9 \
    --artifact-url "$glibc_archive" --checksum "$glibc_digest" --dest "$dest" 2>&1) || status=$?
  if [[ "$status" -ne 0 && "$output" == *"install.verify.glibc_too_old"* \
    && "$output" == *"needs glibc 2.99"* \
    && ( "$output" == *"install.sh --from-source"* || "$output" == *"install.sh --native"* ) \
    && "$output" != *"install.sh --lite"* \
    && "$output" != *"install.verify.version_mismatch"* ]] \
    && [[ "$(installer_file_digest "$dest/fsfs")" == "$incumbent_digest" ]]; then
    echo "[installer][OK]   a glibc-too-new binary is diagnosed and preserves the incumbent"
  else
    echo "[installer][FAIL] glibc loader failure status=$status output=$output"
    FAILURES=$((FAILURES + 1))
  fi
  # The standard profile also points to the static lite build, which needs no
  # glibc; a lite install is never told to install lite.
  status=0
  output=$(env NO_COLOR=1 "FSFS_INSTALL_LOCK_FILE=$work/install.lock" \
    "$installer_shell" "$installer" --offline --version v9.9.9 \
    --artifact-url "$glibc_archive" --checksum "$glibc_digest" --dest "$dest" 2>&1) || status=$?
  if [[ "$status" -ne 0 && "$output" == *"install.verify.glibc_too_old"* \
    && "$output" == *"install.sh --lite"* ]] \
    && [[ "$(installer_file_digest "$dest/fsfs")" == "$incumbent_digest" ]]; then
    echo "[installer][OK]   a standard install below the glibc floor is pointed to --lite"
  else
    echo "[installer][FAIL] standard glibc loader failure status=$status output=$output"
    FAILURES=$((FAILURES + 1))
  fi

  # Observe the live executable while the copy is incomplete, before any
  # rollback can hide damage. Publication must keep the incumbent runnable
  # even when copying the candidate or the rollback copy fails.
  local shim_dir="$work/io-faults" real_cp real_install fault
  real_cp=$(command -v cp)
  real_install=$(command -v install)
  mkdir -p "$shim_dir"
  cat >"$shim_dir/cp" <<'CP_FAULT'
#!/usr/bin/env bash
for target in "$@"; do :; done
if [[ "${FSFS_IO_FAULT:-}" == backup && "$target" == *.incumbent ]]; then
  exit 73
fi
exec "$FSFS_REAL_CP" "$@"
CP_FAULT
  cat >"$shim_dir/install" <<'INSTALL_FAULT'
#!/usr/bin/env bash
observe_incumbent() {
  if cmp -s "$FSFS_LIVE_DEST" "$FSFS_INCUMBENT_SNAPSHOT" \
    && "$FSFS_LIVE_DEST" version | grep -q '1\.0\.0'; then
    printf 'intact\n' >>"$FSFS_PUBLICATION_OBSERVATIONS"
  else
    printf 'damaged\n' >>"$FSFS_PUBLICATION_OBSERVATIONS"
  fi
}
if [[ "${FSFS_IO_FAULT:-}" == restoration ]]; then
  if [[ "$3" == *.incumbent ]]; then
    printf '%s\n' "$3" >"$FSFS_RECOVERY_PATH_RECORD"
  fi
  printf 'partial publication\n' >"$4"
  observe_incumbent
  exit 73
fi
if [[ "${FSFS_IO_FAULT:-}" == publication && "$3" != *.incumbent ]]; then
  printf 'partial publication\n' >"$4"
  observe_incumbent
  exit 73
fi
if [[ "${FSFS_IO_FAULT:-}" == interrupted && "$3" != *.incumbent ]]; then
  printf 'partial publication\n' >"$4"
  observe_incumbent
  kill -TERM "$PPID"
  exit 143
fi
if [[ "${FSFS_IO_FAULT:-}" == observe-success ]]; then
  "$FSFS_REAL_INSTALL" "$@" || exit $?
  observe_incumbent
  exit 0
fi
exec "$FSFS_REAL_INSTALL" "$@"
INSTALL_FAULT
  chmod 0755 "$shim_dir/cp" "$shim_dir/install"
  local incumbent_snapshot="$work/incumbent.snapshot" observations
  cp "$dest/fsfs" "$incumbent_snapshot"
  for fault in backup publication interrupted; do
    observations="$work/observations-$fault"
    status=0
    output=$(env NO_COLOR=1 "PATH=$shim_dir:$PATH" \
      "FSFS_REAL_CP=$real_cp" "FSFS_REAL_INSTALL=$real_install" "FSFS_IO_FAULT=$fault" \
      "FSFS_LIVE_DEST=$dest/fsfs" "FSFS_INCUMBENT_SNAPSHOT=$incumbent_snapshot" \
      "FSFS_PUBLICATION_OBSERVATIONS=$observations" \
      "FSFS_INSTALL_LOCK_FILE=$work/install.lock" \
      "$installer_shell" "$installer" --offline --lite --version v9.9.9 \
      --artifact-url "$archive" --checksum "$digest" --dest "$dest" 2>&1) || status=$?
    local expected_error="upgrade.apply.backup_failed"
    [[ "$fault" == backup ]] || expected_error="upgrade.apply.rollback_triggered"
    if [[ "$status" -ne 0 && "$output" == *"$expected_error"* ]] \
      && [[ "$(installer_file_digest "$dest/fsfs")" == "$incumbent_digest" ]] \
      && "$dest/fsfs" version | grep -q '1\.0\.0' \
      && { [[ "$fault" == backup ]] || [[ "$(cat "$observations")" == intact ]]; } \
      && [[ -z "$(find "$dest" -maxdepth 1 -name '.fsfs.install.*' -print)" ]]; then
      echo "[installer][OK]   $fault failure preserves the working incumbent"
    else
      echo "[installer][FAIL] $fault failure status=$status output=$output"
      FAILURES=$((FAILURES + 1))
    fi
  done

  observations="$work/observations-success"
  status=0
  output=$(env NO_COLOR=1 "PATH=$shim_dir:$PATH" \
    "FSFS_REAL_CP=$real_cp" "FSFS_REAL_INSTALL=$real_install" FSFS_IO_FAULT=observe-success \
    "FSFS_LIVE_DEST=$dest/fsfs" "FSFS_INCUMBENT_SNAPSHOT=$incumbent_snapshot" \
    "FSFS_PUBLICATION_OBSERVATIONS=$observations" "FSFS_INSTALL_LOCK_FILE=$work/install.lock" \
    "$installer_shell" "$installer" --offline --lite --version v9.9.9 \
    --artifact-url "$archive" --checksum "$digest" --dest "$dest" 2>&1) || status=$?
  if [[ "$status" -eq 0 && "$(cat "$observations")" == intact ]] \
    && "$dest/fsfs" version | grep -q '9\.9\.9' \
    && [[ -z "$(find "$dest" -maxdepth 1 -name '.fsfs.install.*' -print)" ]]; then
    echo "[installer][OK]   complete candidate replaces the intact incumbent with no leftover stage"
  else
    echo "[installer][FAIL] atomic publication status=$status output=$output"
    FAILURES=$((FAILURES + 1))
  fi
  installer_write_stub "$dest/fsfs" "1.0.0"

  # 1. Post-install validation fails only once the binary runs from the
  #    destination; the incumbent must come back.
  printf 'fixture-signature\n' >"$archive.minisig"
  status=0
  output=$(env NO_COLOR=1 "FSFS_INSTALL_LOCK_FILE=$work/install.lock" \
    "FSFS_STUB_FAIL_FROM_DEST=$dest" "FSFS_INSTALL_MINISIGN=$verifier" \
    "$installer_shell" "$installer" --offline --version v9.9.9 \
    --artifact-url "$archive" --checksum "$digest" --dest "$dest" --verify 2>&1) || status=$?
  if [[ "$status" -ne 0 && "$output" == *"upgrade.apply.rollback_triggered"* ]] \
    && [[ "$(installer_file_digest "$dest/fsfs")" == "$incumbent_digest" ]] \
    && "$dest/fsfs" version | grep -q '1\.0\.0'; then
    echo "[installer][OK]   a failed post-install check rolls the incumbent back into place"
  else
    echo "[installer][FAIL] post-install rollback status=$status output=${output:-<empty>}"
    FAILURES=$((FAILURES + 1))
  fi

  # 2. A downgrade is refused before anything is staged.
  local old_archive old_digest
  mkdir -p "$work/oldstage"
  installer_write_stub "$work/oldstage/fsfs" "0.5.0"
  old_archive="$work/fsfs-0.5.0-local.tar.gz"
  tar -czf "$old_archive" -C "$work/oldstage" fsfs
  old_digest=$(installer_file_digest "$old_archive")

  status=0
  output=$(env NO_COLOR=1 "FSFS_INSTALL_LOCK_FILE=$work/install.lock" \
    "$installer_shell" "$installer" --offline --version v0.5.0 \
    --artifact-url "$old_archive" --checksum "$old_digest" --dest "$dest" 2>&1) || status=$?
  if [[ "$status" -ne 0 && "$output" == *"upgrade.apply.unsupported_path"* ]] \
    && [[ "$(installer_file_digest "$dest/fsfs")" == "$incumbent_digest" ]]; then
    echo "[installer][OK]   a downgrade is refused with upgrade.apply.unsupported_path"
  else
    echo "[installer][FAIL] downgrade refusal status=$status output=${output:-<empty>}"
    FAILURES=$((FAILURES + 1))
  fi

  # 3. --force overrides the downgrade refusal.
  status=0
  output=$(env NO_COLOR=1 "FSFS_INSTALL_LOCK_FILE=$work/install.lock" \
    "$installer_shell" "$installer" --offline --version v0.5.0 \
    --artifact-url "$old_archive" --checksum "$old_digest" --dest "$dest" --force 2>&1) || status=$?
  if [[ "$status" -eq 0 ]] && "$dest/fsfs" version | grep -q '0\.5\.0'; then
    echo "[installer][OK]   --force permits an explicit downgrade"
  else
    echo "[installer][FAIL] forced downgrade status=$status output=${output:-<empty>}"
    FAILURES=$((FAILURES + 1))
  fi

  # A persistent copy error can defeat both publication and rollback. Atomic
  # staging must preserve the live executable as well as the recovery copy.
  installer_write_stub "$dest/fsfs" "1.0.0"
  local recovery_record="$work/recovery-path" recovery_path=""
  status=0
  output=$(env NO_COLOR=1 "PATH=$shim_dir:$PATH" \
    "FSFS_REAL_CP=$real_cp" "FSFS_REAL_INSTALL=$real_install" \
    "FSFS_LIVE_DEST=$dest/fsfs" "FSFS_INCUMBENT_SNAPSHOT=$incumbent_snapshot" \
    "FSFS_PUBLICATION_OBSERVATIONS=$work/observations-restoration" \
    FSFS_IO_FAULT=restoration "FSFS_RECOVERY_PATH_RECORD=$recovery_record" \
    "FSFS_INSTALL_LOCK_FILE=$work/install.lock" \
    "$installer_shell" "$installer" --offline --lite --version v9.9.9 \
    --artifact-url "$archive" --checksum "$digest" --dest "$dest" 2>&1) || status=$?
  if [[ -f "$recovery_record" ]]; then
    IFS= read -r recovery_path <"$recovery_record"
  fi
  if [[ "$status" -ne 0 && -n "$recovery_path" && -f "$recovery_path" ]] \
    && [[ "$output" == *"restoring the previous fsfs also failed"* ]] \
    && [[ "$output" == *"$recovery_path"* ]] \
    && [[ "$(installer_file_digest "$recovery_path")" == "$incumbent_digest" ]] \
    && [[ "$(installer_file_digest "$dest/fsfs")" == "$incumbent_digest" ]] \
    && [[ "$(cat "$work/observations-restoration")" == $'intact\nintact' ]]; then
    echo "[installer][OK]   failed restoration preserves the live incumbent and reports its recovery copy"
  else
    echo "[installer][FAIL] restoration failure status=$status recovery=$recovery_path output=$output"
    FAILURES=$((FAILURES + 1))
  fi

  rm -rf "$work"
}

check_model_features() {
  echo "[model-features] validating loader-capable defaults, explicit lite, and embedded release lanes"
  if ! command -v python3 >/dev/null 2>&1; then
    echo "[model-features][FAIL] python3 is required for TOML and workflow checks"
    FAILURES=$((FAILURES + 1))
    return
  fi

  if python3 - "$ROOT_DIR" <<'PY'
import pathlib
import re
import shlex
import sys
import tomllib

root = pathlib.Path(sys.argv[1])
manifest_path = root / "crates/frankensearch-fsfs/Cargo.toml"
workflow_path = root / ".github/workflows/ci.yml"
installer_path = root / "install.sh"
crate_readme_path = root / "crates/frankensearch-fsfs/README.md"
root_readme_path = root / "README.md"
contract_path = root / "docs/fsfs-packaging-release-install-contract.md"
quickstart_path = root / "crates/frankensearch-fsfs/tests/default_build_quickstart.rs"
embed_manifest_path = root / "crates/frankensearch-embed/src/model_manifest.rs"
embed_lib_path = root / "crates/frankensearch-embed/src/lib.rs"
bundled_models_path = root / "crates/frankensearch-embed/src/bundled_default_models.rs"
runtime_path = root / "crates/frankensearch-fsfs/src/runtime.rs"
auto_detect_path = root / "crates/frankensearch-embed/src/auto_detect.rs"
rch_deps_path = root / "scripts/rch-ensure-deps.sh"

with manifest_path.open("rb") as handle:
    manifest = tomllib.load(handle)

failures: list[str] = []


def require(condition: bool, message: str) -> None:
    if not condition:
        failures.append(message)


features = manifest.get("features", {})
require(
    features.get("default") == ["semantic-loaders", "rerank"],
    "frankensearch-fsfs default must select semantic-loaders and native reranking",
)
rerank_dependency = manifest.get("dependencies", {}).get("frankensearch-rerank", {})
require(
    features.get("rerank") == ["dep:frankensearch-rerank"]
    and rerank_dependency.get("optional") is True
    and rerank_dependency.get("default-features") is False
    and rerank_dependency.get("features") == ["native"],
    "rerank must retain the explicit optional native backend",
)
require(
    features.get("semantic-support") == ["frankensearch-embed/model2vec"],
    "semantic-support must compile the registered fast model implementation",
)
require(
    features.get("semantic-loaders")
    == [
        "semantic-support",
        "frankensearch-embed/fastembed",
    ],
    "semantic-loaders must compile both registered model implementations",
)
require(
    features.get("semantic-native") == ["semantic-support", "rerank"],
    "semantic-native must pair the shared fast loader with the native quality backend",
)
require(
    features.get("embedded-models")
    == [
        "semantic-loaders",
        "frankensearch-embed/bundled-default-models",
    ],
    "embedded-models must add pinned bundled bytes to the semantic loaders",
)
embed_dependency = manifest.get("dependencies", {}).get("frankensearch-embed", {})
require(
    embed_dependency.get("default-features") is False
    and embed_dependency.get("features") == ["hash", "download"],
    "fsfs must keep hash-control and verified acquisition explicit at the dependency boundary",
)
quickstart_target = next(
    (
        target
        for target in manifest.get("test", [])
        if target.get("name") == "default_build_quickstart"
    ),
    None,
)
require(
    quickstart_target is not None
    and quickstart_target.get("required-features") == ["semantic-support"],
    "default quickstart must compile under both supported semantic profiles",
)
quickstart = quickstart_path.read_text(encoding="utf-8")
dsr_quality = (root / "scripts/quality-gate.sh").read_text(encoding="utf-8")
executable_quickstart = (root / "scripts/check_fsfs_executable_quickstart.sh").read_text(encoding="utf-8")
require(
    '#[cfg(not(feature = "embedded-models"))]\nmod loader_only {' in quickstart,
    "stock-default quickstart tests must run only when embedded bytes are absent",
)
require(
    'compile_error!(' not in quickstart
    and "fn embedded_release_profile_retains_semantic_loaders()" in quickstart,
    "the supported embedded profile must compile an explicit semantic-loader sentinel",
)
for evidence_marker in (
    "stage=stock-default-contract event=start",
    "stage=status-missing event=verified",
    "stage=doctor-failure event=verified",
    "stage=model-verification event=verified",
    "stage=cli-model-verify event=verified",
    "stage=durable-vector event=verified",
    "stage=index-one-shot event=verified",
    "stage=status-verified event=verified",
    "stage=doctor-success event=verified",
    "stage=real-model-semantic-only event=verified",
    "stage=hybrid-control event=verified",
):
    require(
        evidence_marker in quickstart,
        f"default quickstart missing stable success evidence marker: {evidence_marker}",
    )

workflow = workflow_path.read_text(encoding="utf-8")
rch_deps = rch_deps_path.read_text(encoding="utf-8")


def job(name: str) -> str:
    match = re.search(
        rf"^  {re.escape(name)}:\n(?P<body>.*?)(?=^  [A-Za-z0-9_-]+:\n|\Z)",
        workflow,
        flags=re.MULTILINE | re.DOTALL,
    )
    if match is None:
        failures.append(f"workflow job missing: {name}")
        return ""
    return match.group("body")


quality = job("quality")
installer_platform = job("installer-platform")
release = job("release-build")
lite = job("release-build-lite")
release_publish = job("release-publish")
crates_publish = job("publish-crates")
quality_lines = {line.strip() for line in quality.splitlines()}
release_lines = {line.strip() for line in release.splitlines()}

release_targets = re.findall(r"^\s+target:\s+([^\s#]+)", release, flags=re.MULTILINE)
lite_targets = re.findall(r"^\s+target:\s+([^\s#]+)", lite, flags=re.MULTILINE)
installer_targets = re.findall(
    r"^\s+target:\s+([^\s#]+)", installer_platform, flags=re.MULTILINE
)
require(
    installer_targets
    == [
        "x86_64-unknown-linux-gnu",
        "aarch64-unknown-linux-gnu",
        "aarch64-apple-darwin",
        "x86_64-apple-darwin",
    ],
    f"native installer proof target matrix drifted: {installer_targets}",
)
require(
    "ubuntu-24.04-arm" in installer_platform,
    "native Linux aarch64 installer proof must use the GitHub-hosted ARM runner",
)
require(
    "toolchain: nightly-2026-08-25" in installer_platform
    and "components: rustfmt, clippy" in installer_platform,
    "installer proof must install every component pinned by rust-toolchain.toml",
)
require(
    "FSFS_INSTALL_EXPECTED_PROFILE: ${{ matrix.expected_profile }}" in installer_platform,
    "installer proof must select the native contract from the declared profile",
)
require(
    "python3 -m venv" in installer_platform
    and '"${validator_venv}/bin/python" -m pip install --upgrade pip jsonschema'
    in installer_platform
    and '>>"${GITHUB_PATH}"' in installer_platform
    and "pip install --user" not in installer_platform,
    "installer proof must provision jsonschema in an isolated cross-platform venv",
)
require(
    "loader_only::default_build_indexes_and_returns_a_real_hybrid_result"
    in installer_platform
    and "FRANKENSEARCH_REQUIRE_SEMANTIC_E2E: \"1\"" in installer_platform
    and "FSFS_E2E_BINARY: ${{ runner.temp }}/fsfs-installer-platform/bin/fsfs"
    in installer_platform
    and 'std::env::var_os("FSFS_E2E_BINARY")' in quickstart
    and "matrix.expected_profile == 'semantic-loaders'" in installer_platform,
    "semantic installer targets must execute the installed binary in the real offline quickstart",
)
bootstrap_fast_cmaes = re.search(r'^FAST_CMAES_REF="([0-9a-f]{40})"$', rch_deps, re.MULTILINE)
workflow_fast_cmaes_refs = set(
    re.findall(r'^\s+fast_cmaes_ref="([0-9a-f]{40})"$', workflow, re.MULTILINE)
)
require(
    bootstrap_fast_cmaes is not None
    and workflow_fast_cmaes_refs == {bootstrap_fast_cmaes.group(1)},
    "workflow fast_cmaes refs must match the authoritative RCH bootstrap pin: "
    f"workflow={sorted(workflow_fast_cmaes_refs)} bootstrap="
    f"{bootstrap_fast_cmaes.group(1) if bootstrap_fast_cmaes else '<missing>'}",
)
require(
    release_targets == ["aarch64-apple-darwin", "x86_64-pc-windows-msvc"],
    f"full embedded release target matrix drifted: {release_targets}",
)
require(
    lite_targets
    == [
        "x86_64-unknown-linux-musl",
        "aarch64-unknown-linux-musl",
        "x86_64-apple-darwin",
        "aarch64-apple-darwin",
    ],
    f"explicit lite release target matrix drifted: {lite_targets}",
)
require(
    "installer_archive_path" not in lite,
    "explicit-lite archives must not publish or require the semantic installer alias",
)


def has_command(lines: set[str], command: str) -> bool:
    return command in lines or f"run: {command}" in lines

provision = "scripts/rch-ensure-deps.sh --models-only"
verify = "scripts/rch-ensure-deps.sh --models-only --check"
default_check = "cargo check --workspace --all-targets"
model_free_check = "cargo check -p frankensearch-fsfs --no-default-features"
embedded_check = (
    "cargo check -p frankensearch-fsfs --no-default-features "
    "--features embedded-models"
)
embedded_build = (
    'cargo build -p frankensearch-fsfs --release '
    '--target "${{ matrix.target }}" --no-default-features '
    "--features embedded-models"
)

for command in (default_check, model_free_check, provision, verify, embedded_check):
    require(has_command(quality_lines, command), f"quality job missing command: {command}")
if all(command in quality for command in (default_check, provision, embedded_check)):
    require(
        quality.index(default_check) < quality.index(provision) < quality.index(embedded_check),
        "quality must compile artifact-independent defaults before provisioning embedded inputs",
    )

missing_e2e = "loader_only::default_build_without_models_fails_closed_with_actionable_guidance"
real_e2e = "loader_only::default_build_indexes_and_returns_a_real_hybrid_result"


def runs_stock_e2e(script: str) -> bool:
    # Verify the invocation as a unit. Flags in comments, skipped stages or a
    # second cargo command cannot count towards the real-model run.
    stage = script.partition("if want e2e; then")[2].partition("\nfi")[0]
    commands = [shlex.split(line, comments=True)
                for line in stage.replace("\\\n", " ").splitlines()
                if line.lstrip().startswith("run_stage e2e ")]
    if len(commands) != 1:
        return False
    command = commands[0]
    environment = {"FSFS_DEFAULT_E2E_MODEL_DIR=$MODEL_DIR",
                   "FRANKENSEARCH_RECOVERY_E2E_MODEL_DIR=$MODEL_DIR",
                   "FRANKENSEARCH_REQUIRE_SEMANTIC_E2E=1"}
    if (command[:3] != ["run_stage", "e2e", "env"] or set(command[3:6]) != environment
            or command[6:11] != ["cargo", "test", "--locked", "-p", "frankensearch-fsfs"]
            or command[-2:] != ["--", "--include-ignored"]):
        return False
    selectors = command[11:-2]
    return (selectors[::2] == ["--test"] * (len(selectors) // 2)
            and {"default_build_quickstart", "recovery_cli"} <= set(selectors[1::2]))


require(
    missing_e2e.removeprefix("loader_only::") in quickstart
    and real_e2e.removeprefix("loader_only::") in quickstart
    and runs_stock_e2e(dsr_quality),
    "real-host DSR must run locked stock quickstart and recovery_cli tests with registered models and --include-ignored",
)
require(
    'scripts/check_fsfs_executable_quickstart.sh --negative-probes --require-source --keep-artifacts' in dsr_quality
    and "receipt.json" in executable_quickstart
    and "Artifacts retained at:" in executable_quickstart
    and 'rm -rf' not in executable_quickstart,
    "DSR must require source-bound executable acceptance and retain positive/failure artifacts",
)
for lane in ("corrupt-model", "semantic-only", "hybrid", "progressive", "warm-offline"):
    require(lane in executable_quickstart, f"executable quickstart missing lane: {lane}")

for platform in (
    "ubuntu-latest",
    "macos-15",
    "macos-15-intel",
    "x86_64-apple-darwin",
    "aarch64-apple-darwin",
):
    require(platform in installer_platform, f"installer platform job missing lane: {platform}")
require(
    "/bin/bash scripts/check_fsfs_packaging_release_install_contract.sh --mode installer"
    in installer_platform
    and "install.sh install-built target/release/fsfs" in installer_platform
    and "--no-default-features" in installer_platform,
    "installer platform job must use the platform system shell and install a built semantic/lite profile",
)

for command in (provision, verify, embedded_build):
    require(has_command(release_lines, command), f"full release job missing command: {command}")
if all(command in release for command in (provision, verify, embedded_build)):
    require(
        release.index(provision) < release.index(verify) < release.index(embedded_build),
        "full release must provision, verify, then build embedded models",
    )
require(
    'archive_base="fsfs-${version_bare}-${TARGET_TRIPLE}"' in release
    and '"profile": "embedded"' in release
    and '"semantic_loaders": true' in release
    and '"embedded_models": true' in release,
    "full release artifacts must carry embedded-profile capability metadata",
)

lite_builds = [
    line.strip()
    for line in lite.splitlines()
    if line.strip().startswith(("cargo build ", "cargo zigbuild "))
]
require(len(lite_builds) == 2, "lite release job must retain both Cargo and zigbuild lanes")
require(
    bool(lite_builds) and all("--no-default-features" in line for line in lite_builds),
    "every lite release build must use --no-default-features",
)
require(
    "embedded-models" not in lite,
    "lite release job must not select or provision embedded models",
)
require(
    'archive_base="fsfs-lite-${version_bare}-${TARGET_TRIPLE}"' in lite
    and '"profile": "lite"' in lite
    and '"semantic_loaders": false' in lite
    and '"embedded_models": false' in lite,
    "lite release artifacts must remain distinctly named and carry model-free capability metadata",
)

require(
    "needs.release-build.result == 'success'" in release_publish
    and "needs.release-build-lite.result == 'success'" in release_publish
    and "needs.release-build.result == 'success' ||" not in release_publish
    and "Validate exact six-profile release inventory" in release_publish
    and "release.inventory.exact_six: PASS" in release_publish
    and "release.inventory.checksum_mismatch" in release_publish,
    "release-publish must require both build jobs and verify the exact six artifact/checksum pairs",
)

# bd-0zrer: the contract's Required Reason Codes list declares
# release.build.missing_target and release.publish.asset_upload_failed, but the
# release lanes emitted only their own release.inventory.* vocabulary, so both
# declared codes had no emitter anywhere in the repo. Gate them here, or a later
# edit silently drops them again and no test notices.
require(
    "release.build.missing_target:" in release
    and "release.build.missing_target:" in lite,
    "both release build jobs must emit release.build.missing_target when a target artifact is absent",
)
require(
    "release.publish.asset_upload_failed:" in release_publish
    and "steps.publish_release.outcome == 'failure'" in release_publish,
    "release-publish must emit release.publish.asset_upload_failed when asset upload fails",
)

for forbidden in ("--models-only", "embedded-models", "FRANKENSEARCH_BUNDLED_MODELS_SOURCE_DIR"):
    require(
        forbidden not in crates_publish,
        f"publish-crates must not require model input: {forbidden}",
    )

installer = installer_path.read_text(encoding="utf-8")
crate_readme = crate_readme_path.read_text(encoding="utf-8")
root_readme = root_readme_path.read_text(encoding="utf-8")
contract = contract_path.read_text(encoding="utf-8")
embed_manifest = embed_manifest_path.read_text(encoding="utf-8")
embed_lib = embed_lib_path.read_text(encoding="utf-8")
bundled_models = bundled_models_path.read_text(encoding="utf-8")
runtime = runtime_path.read_text(encoding="utf-8")
auto_detect = auto_detect_path.read_text(encoding="utf-8")
require(
    "cargo build --release -p frankensearch-fsfs --no-default-features" in installer,
    "installer --lite source lane must remain explicitly model-free",
)
require(
    "cargo build --release -p frankensearch-fsfs)" in installer,
    "ordinary source installation must exercise the loader-capable Cargo default",
)
provision_call = 'provision_default_semantic_models "$BIN"'
source_install = 'install_binary "$BIN" "$DEST/${BINARY_NAME}"'
artifact_start = installer.index('[ -x "$BIN" ] || { err "Binary not found in archive"; exit 1; }')
artifact_section = installer[artifact_start:]
require(
    'for model_id in potion-multilingual-128m "$quality_model"; do' in installer
    and '"$staged_binary" download-models "$model_id"' in installer
    and 'verify_flags=(--verify)' in installer and '"${verify_flags[@]}"' in installer,
    "ordinary source installation must explicitly provision and verify both default search models",
)
require(
    provision_call in installer
    and source_install in installer
    and installer.index(provision_call) < installer.index(source_install),
    "ordinary source installation must verify semantic models before replacing the destination binary",
)
require(
    provision_call in artifact_section
    and source_install in artifact_section
    and artifact_section.index(provision_call) < artifact_section.index(source_install),
    "ordinary release artifact installation must verify semantic models before replacing the destination binary",
)
def documents_stock_setup(readme: str) -> bool:
    blocks = re.findall(r"^```(?:bash|sh)\n(.*?)^```$", readme, re.MULTILINE | re.DOTALL)
    commands = iter(line.strip() for block in blocks for line in block.splitlines())
    models = ("potion-multilingual-128m", "all-minilm-l6-v2")
    expected = ["cargo build --locked -p frankensearch-fsfs --bin fsfs",
                *(f"fsfs download-models {model}" for model in models),
                *(f"fsfs download-models {model} --verify-loader --offline" for model in models)]
    return all(command in commands for command in expected)


require(documents_stock_setup(crate_readme),
        "crate README must show a stock build, both downloads and offline loader verification in order")
require(
    "Building default semantic-loader variant" in installer
    and "download-models potion-multilingual-128m" in installer,
    "installer source default must compile loaders and prescribe verified model acquisition",
)


def require_quickstart_order(block: str, renderer: str) -> None:
    commands = [
        "download-models potion-multilingual-128m",
        "download-models all-minilm-l6-v2",
        "download-models potion-multilingual-128m --verify",
        "download-models all-minilm-l6-v2 --verify",
        "index /path/to/files",
        'search "your query"' if renderer == "gum" else 'search \\"your query\\"',
    ]
    missing = [command for command in commands if command not in block]
    require(not missing, f"installer {renderer} quickstart missing commands: {missing}")
    if not missing:
        positions = [block.index(command) for command in commands]
        require(
            positions == sorted(positions),
            f"installer {renderer} quickstart must download, verify, index, then search",
        )


source_start = installer.index('info "Semantic loaders installed.')
source_end = installer.index('ok "Done. Binary at:', source_start)
source_quickstart = installer[source_start:source_end]
gum_start = installer.index('if [ "$HAS_GUM" -eq 1 ]', source_end)
plain_start = installer.index("\nelse\n", gum_start)
require_quickstart_order(source_quickstart, "source")
require_quickstart_order(installer[gum_start:plain_start], "gum")
require_quickstart_order(installer[plain_start:], "plain")
# The default route's fallback must be a loud, from-source build of the
# loader-capable profile (GH#36 wording), and the installer must never
# compose the lite artifact name on that route.
require(
    "Falling back to a FROM-SOURCE build" in installer
    and "compiles the semantic-loader profile" in installer
    and 'artifact_basename "$LITE"' in installer
    and "fsfs-lite-${VERSION_BARE}" not in installer,
    "ordinary installation must never silently substitute the explicit loader-free lite profile",
)
require(
    "unsupported-semantic" in installer
    and "unsupported_platform" in installer
    and "x86_64-apple-darwin" in installer,
    "Intel macOS must fail with a typed semantic-install outcome instead of an impossible source fallback",
)
unsupported_gate = (
    'if [ "$LITE" -eq 0 ] && [ "$NATIVE" -eq 0 ] && [ "$TARGET" = "x86_64-apple-darwin" ]; then\n'
    '  fail_unsupported_semantic_platform "$TARGET"'
)
require(
    unsupported_gate in installer
    and installer.index(unsupported_gate) < installer.index("\nresolve_version\n")
    and "versionless" not in installer
    and "FALLBACK_TAR" not in installer
    and "FALLBACK_URL" not in installer,
    "Intel macOS must reject before version/network resolution and no generic artifact fallback may remain",
)
require(
    'CHECKSUM="SKIP"' not in installer
    and "skipping checksum verification" not in installer.lower()
    and "refusing to install an unverified artifact" in installer,
    "release artifact installation must fail closed when integrity cannot be verified",
)
require(
    "plain default" in contract
    and "no Cargo feature flag or rebuild is permitted" in contract,
    "release contract must require a no-hidden-feature default semantic path",
)
contract_words = " ".join(contract.split())
require(
    all(
        marker in contract_words
        for marker in (
            "The earlier exact-six matrix required full embedded Apple Silicon **and Windows**",
            "does not lower that target or certify a release",
            "The required explicit model-free lite targets remain:",
            "`profile` (`default` for external-model loaders, `embedded`, or `lite`)",
            "Intel macOS remains unsupported for the ordinary semantic installer",
        )
    ),
    "release contract must distinguish current capability profiles from outstanding platform obligations",
)
require(
    "typed nonzero error" in contract
    and "Status MUST NOT claim that a verified cache is loadable" in contract
    and "`fsfs doctor` MUST" in contract,
    "release contract must distinguish manifest status from loader-probed readiness",
)
require(
    re.search(
        r"Downloading model files alone MUST NOT be\s+presented as enabling semantic execution in this deliberately stripped binary",
        contract,
    ) is not None,
    "release contract must preserve the explicit lite capability boundary",
)
require(
    "## Quick Start (60 Seconds)" not in root_readme
    and "fsfs download-models potion-multilingual-128m" in root_readme
    and "fsfs download-models all-minilm-l6-v2 --verify" in root_readme
    and root_readme.index("fsfs download-models potion-multilingual-128m")
    < root_readme.index("fsfs index ./my-project"),
    "root Quick Start must provision and verify both semantic tiers before indexing",
)
require(
    "pub fn write_verification_marker" not in embed_manifest
    and "write_verification_marker" not in embed_lib
    and "pub fn verify_dir_and_record" in embed_manifest
    and embed_manifest.count("write_verification_marker_atomic(") == 2,
    "only the full-SHA verification boundary may call the private atomic receipt writer",
)
def verifies_installed_model(source: str) -> bool:
    # Tie the verification receipt to the registered cache path, including
    # an alternate installation. A call in a test or a status probe is insufficient.
    body = source.partition("async fn collect_download_models_payload(")[2].partition("let entry = match operation")[0]
    resolved = re.search(r"(?m)^\s*let (\w+) = Self::registered_model_cache_path\(&manifest, &model_root\)\?;", body)
    if not resolved:
        return False
    verify = re.search(r'(?m)^\s*} else if operation == "verify" \{\s*'
                       r'verify_dir_and_record\(&manifest, &(\w+)\)\?;', body[resolved.end():])
    return verify is not None and verify[1] == resolved[1]


require(
    "verify_dir_and_record(self, staged_dir)?" in embed_manifest
    and "verify_dir_and_record(manifest, model_dir)" in bundled_models
    and verifies_installed_model(runtime),
    "explicit verification, staged download promotion, and bundled promotion must mint through one boundary",
)
collect_model_statuses = runtime[
    runtime.index("fn collect_model_statuses") : runtime.index("fn collect_model_status(")
]
require(
    "ensure_default_semantic_models" not in collect_model_statuses
    and "materialize_bundled_default_models" not in auto_detect
    and ".fsfs_doctor_probe" not in runtime
    and "effective writability is unknown/not tested" in runtime,
    "auto-detect, status, and doctor must remain observational",
)
require(
    "fn prepare_bundled_semantic_models_for_execution" in runtime
    and "self.prepare_bundled_semantic_models_for_execution()?;" in runtime
    and "bundled_semantic_models_status_and_doctor_are_observational" in runtime
    and "bundled_semantic_models_materialize_once_at_execution" in runtime,
    "semantic execution must own bundled preparation with observer and idempotence tests",
)

if failures:
    for failure in failures:
        print(f"[model-features][FAIL] {failure}")
    raise SystemExit(1)

print("[model-features][OK] source defaults compile loaders without embedding model artifacts")
PY
  then
    :
  else
    FAILURES=$((FAILURES + 1))
  fi

  local default_tree lite_tree all_features_tree
  if ! default_tree="$(
    cargo tree --locked -p frankensearch-fsfs --edges normal --prefix none
  )"; then
    echo "[model-features][FAIL] cargo tree failed for the default profile"
    FAILURES=$((FAILURES + 1))
    return
  fi
  if ! lite_tree="$(
    cargo tree --locked -p frankensearch-fsfs --no-default-features --edges normal --prefix none
  )"; then
    echo "[model-features][FAIL] cargo tree failed for the explicit lite profile"
    FAILURES=$((FAILURES + 1))
    return
  fi
  if ! all_features_tree="$(
    cargo tree --locked -p frankensearch-fsfs --all-features --edges normal --prefix none
  )"; then
    echo "[model-features][FAIL] cargo tree failed for the all-features profile"
    FAILURES=$((FAILURES + 1))
    return
  fi

  local package
  for package in fastembed safetensors tokenizers; do
    if ! grep -Eq "^${package} v" <<<"$default_tree"; then
      echo "[model-features][FAIL] default profile lacks required loader package: $package"
      FAILURES=$((FAILURES + 1))
    fi
    if grep -Eq "^${package} v" <<<"$lite_tree"; then
      echo "[model-features][FAIL] explicit lite profile contains loader package: $package"
      FAILURES=$((FAILURES + 1))
    fi
  done

  local lane tree forbidden
  for lane in default lite all-features; do
    case "$lane" in
      default) tree="$default_tree" ;;
      lite) tree="$lite_tree" ;;
      all-features) tree="$all_features_tree" ;;
    esac
    for forbidden in tokio hyper reqwest axum tower async-std smol; do
      if grep -Eq "^${forbidden}([ -][^ ]*)? v" <<<"$tree"; then
        echo "[model-features][FAIL] $lane profile contains forbidden async package family: $forbidden"
        FAILURES=$((FAILURES + 1))
      fi
    done
  done

  if ((FAILURES == 0)); then
    echo "[model-features][OK] default has both real loaders; lite omits them; all profiles exclude forbidden async stacks"
  fi
}

if [[ "$MODE" == "unit" || "$MODE" == "all" ]]; then
  check_unit
fi
if [[ "$MODE" == "integration" || "$MODE" == "all" ]]; then
  check_integration
fi
if [[ "$MODE" == "e2e" || "$MODE" == "all" ]]; then
  check_e2e
fi
if [[ "$MODE" == "installer-behavior" ]]; then
  check_installer_behavior
fi
if [[ "$MODE" == "installer" || "$MODE" == "all" || "$MODE" == "model-features" ]]; then
  # Cargo.lock is checked in and is the release dependency snapshot. Validate
  # it without rewriting it: generating a replacement here would let a stale
  # manifest/lock pair pass the later --locked gates against different bytes
  # than the repository actually reviewed.
  if [[ ! -f "$ROOT_DIR/Cargo.lock" ]]; then
    echo "[lockfile][FAIL] checked-in Cargo.lock is missing"
    FAILURES=$((FAILURES + 1))
  # Metadata does not compile. The native gate exports a compiler bypass
  # that remote-only Cargo clients correctly reject before reading Cargo.lock.
  elif (cd "$ROOT_DIR" && env -u RCH_DISABLE -u RCH_CARGO_WRAPPER_BYPASS \
      cargo metadata --locked --no-deps --format-version 1 >/dev/null); then
    echo "[lockfile][OK]   checked-in dependency snapshot is current"
  else
    echo "[lockfile][FAIL] cargo metadata could not validate the checked-in workspace"
    FAILURES=$((FAILURES + 1))
  fi
  check_installer_behavior
fi
if [[ "$MODE" == "installer" || "$MODE" == "all" ]]; then
  check_installer_preflight
  if [[ "$INSTALLER_EXPECTED_PROFILE" == "semantic-loaders" ]]; then
    check_installer_offline_e2e
  else
    check_installer_unsupported_native_e2e
  fi
  check_installer_release_policy
  if ! python3 -B "$ROOT_DIR/scripts/test_fsfs_upgrade.py"; then
    FAILURES=$((FAILURES + 1))
  fi
  if [[ "$INSTALLER_EXPECTED_PROFILE" == "semantic-loaders" ]]; then
    check_installer_rollback_e2e
  fi
fi
if [[ "$MODE" == "model-features" || "$MODE" == "all" ]]; then
  check_model_features
fi
if [[ "$MODE" == "all" ]]; then
  if ! python3 -B "$ROOT_DIR/scripts/test_fsfs_dsr_release.py"; then
    FAILURES=$((FAILURES + 1))
  fi
  if ! python3 -B "$ROOT_DIR/scripts/test_fsfs_proxy_binary.py"; then
    FAILURES=$((FAILURES + 1))
  fi
fi

if ((FAILURES > 0)); then
  echo "Result: FAIL ($FAILURES violation(s))"
  exit 1
fi

echo "Result: PASS"
