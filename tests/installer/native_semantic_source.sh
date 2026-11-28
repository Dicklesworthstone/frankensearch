#!/usr/bin/env bash
# Run the real installer with local stand-ins for the source build and candidate.
set -euo pipefail
installer=$(cd "$(dirname "$0")/../.." && pwd)/install.sh
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/tools" "$work/staging files" "$work/dest"
export FSFS_INSTALL_MIN_DEST_MB=1 FSFS_INSTALL_MIN_STAGE_SOURCE_MB=1
export FSFS_TEST_WORK="$work" RUSTUP_INIT_SKIP=1 NO_COLOR=1
export TMPDIR="$work/staging files" FSFS_INSTALL_LOCK_FILE="$work/install.lock"
unset VERSION ARTIFACT_URL CHECKSUM CHECKSUM_URL
cat >"$work/tools/uname" <<'SH'
#!/bin/sh
case "$1" in -s) echo "${FSFS_TEST_OS:-Darwin}";; -m) echo x86_64;; *) exit 1;; esac
SH
cat >"$work/tools/git" <<'SH'
#!/usr/bin/env bash
set -eu
[[ "$1" == clone && "$*" == *'--branch v1.13.0 '* ]]
mkdir -p "${!#}"
SH
cat >"$work/tools/cargo" <<'SH'
#!/bin/sh
set -eu
[ "$*" = 'build --release -p frankensearch-fsfs --no-default-features --features semantic-native' ]
mkdir -p target/release
cp "$FSFS_TEST_WORK/candidate" target/release/fsfs
SH
cat >"$work/candidate" <<'SH'
#!/usr/bin/env bash
set -eu
echo "$*" >> "$FSFS_TEST_WORK/calls"
if [[ "${FSFS_TEST_OFFLINE:-0}" == 1 ]] && {
  [[ "${FRANKENSEARCH_OFFLINE:-}" != 1 || "${FSFS_OFFLINE:-}" != 1 ]] ||
  [[ "${FRANKENSEARCH_CHECK_UPDATES:-}" != 0 || "${FSFS_CHECK_UPDATES:-}" != 0 ]];
}; then
  echo "$1" >> "$FSFS_TEST_WORK/offline-policy-violations"
fi
quality=all-minilm-l6-v2-native
if [[ "${FSFS_TEST_STANDARD:-0}" == 1 ]]; then quality=all-minilm-l6-v2; fi
case "$1" in
  version) echo 'fsfs 1.13.0' ;;
  help)
    case "$FSFS_TEST_CASE" in loader*) echo 'download-models --verify-loader';; *) echo 'fsfs doctor';; esac ;;
  download-models)
    if [[ "${FSFS_TEST_OFFLINE:-0}" == 1 ]]; then [[ " $* " == *' --offline '* ]]; fi
    [ "$2" = potion-multilingual-128m ] || [ "$2" = "$quality" ]
    if [[ "${3:-}" == --verify-loader ]]; then
      [[ "$4" == --offline ]]
      [[ "$FSFS_TEST_CASE" != loader-fail || "$2" != "$quality" ]]
    elif [[ " $* " == *' --format json '* ]]; then
      [[ "$3" == --verify && "$2" == "$quality" ]]
      printf '{"ok":true,"data":{"model_root":"%s/custom model cache","models":[{"id":"%s","verified":true}]}}\n' "$FSFS_TEST_WORK" "$quality"
    else
      [[ "$#" == 2 || "$3" == --verify ]]
    fi ;;
  doctor)
    [[ "${FRANKENSEARCH_PRESSURE_DEGRADATION_OVERRIDE:-}" == auto ]]
    [[ "$2 $3 $4 $5" == '--offline --format json --index-dir' ]]
    [[ "$6" == "$TMPDIR/"* && -d "$6" && -z "$(ls -A "$6")" ]]
    [[ "$7" == --config && "$9" == --no-fast-only ]]
    [[ "$FRANKENSEARCH_MODEL_DIR" == "$FSFS_TEST_WORK/custom model cache" ]]
    grep -Fxq "quality_model = \"$quality\"" "$8"
    grep -Fxq 'fast_model = "potion-multilingual-128m"' "$8"
    case "$FSFS_TEST_CASE" in
      failure) exit 1;;
      envelope) echo '{"ok":false,"error":{"code":"doctor_failed"}}'; exit;;
    esac
    [[ "$FSFS_TEST_CASE" != wrong-model ]] || quality=some-other-quality-model
    verdict=pass
    [[ "$FSFS_TEST_CASE" != warn ]] || verdict=warn
    printf '{"ok":true,"data":{"overall":"warn","checks":[{"name":"model.fast","verdict":"pass","detail":"potion-multilingual-128M is manifest-verified and loadable at /m"},{"name":"model.quality","verdict":"%s","detail":"%s is manifest-verified and loadable at /q"}]}}\n' "$verdict" "$quality"
    ;;
  *) exit 9 ;;
esac
SH
chmod +x "$work/tools/"* "$work/candidate"
export PATH="$work/tools:$PATH"
args=(--version v1.13.0 --quiet --dest "$work/dest" --native)
for FSFS_TEST_CASE in loader doctor wrong-model warn envelope failure loader-fail; do
  export FSFS_TEST_CASE
  printf '#!/bin/sh\necho "fsfs 1.12.0"\n' >"$work/dest/fsfs"
  chmod +x "$work/dest/fsfs"
  cp "$work/dest/fsfs" "$work/incumbent"
  : >"$work/calls"
  status=0
  bash "$installer" "${args[@]}" >"$work/output" 2>&1 || status=$?
  case "$FSFS_TEST_CASE" in
    loader|doctor)
      if [[ "$status" != 0 ]]; then cat "$work/output" >&2; exit 1; fi
      cmp "$work/dest/fsfs" "$work/candidate"
      for id in potion-multilingual-128m all-minilm-l6-v2-native; do
        grep -Fxq "download-models $id" "$work/calls"
        if [[ "$FSFS_TEST_CASE" == loader ]]; then
          grep -Fxq "download-models $id --verify-loader --offline" "$work/calls"
        elif [[ "$id" == all-minilm-l6-v2-native ]]; then
          grep -Fxq "download-models $id --verify --format json" "$work/calls"
        else
          grep -Fxq "download-models $id --verify" "$work/calls"
        fi
      done ;;
    *)
      [[ "$status" != 0 ]]
      cmp "$work/dest/fsfs" "$work/incumbent" ;;
  esac
  case "$FSFS_TEST_CASE" in
    loader*) if grep -q '^doctor ' "$work/calls"; then exit 1; fi ;;
    *) grep -q '^doctor --offline --format json --index-dir ' "$work/calls" ;;
  esac
done
export FSFS_TEST_CASE=loader FSFS_TEST_OS=Linux
bash "$installer" "${args[@]}"
cmp "$work/dest/fsfs" "$work/candidate"
for conflicting in '--lite' '--offline' '--verify' '--artifact-url archive' '--checksum 1234' '--checksum-url file'; do
  read -ra extra <<<"$conflicting"
  : >"$work/calls"
  if bash "$installer" "${args[@]}" "${extra[@]}" >"$work/output" 2>&1; then exit 1; fi
  [[ ! -s "$work/calls" ]]
  cmp "$work/dest/fsfs" "$work/candidate"
done
# Request the ordinary semantic profile from a local release archive. A
# checksum and two verified model files still cannot qualify a lite binary.
export FRANKENSEARCH_PRESSURE_DEGRADATION_OVERRIDE=force_embed_deferred
export FSFS_TEST_STANDARD=1 FSFS_TEST_OFFLINE=1 FSFS_INSTALL_MIN_STAGE_ARTIFACT_MB=1
# Explicit CLI intent must override the parent shell's online/update policy.
export FRANKENSEARCH_OFFLINE=0 FSFS_OFFLINE=0 FRANKENSEARCH_CHECK_UPDATES=1 FSFS_CHECK_UPDATES=1
mkdir "$work/archive"
cp "$work/candidate" "$work/archive/fsfs"
tar -czf "$work/standard.tar.gz" -C "$work/archive" fsfs
if command -v sha256sum >/dev/null 2>&1; then
  digest=$(sha256sum "$work/standard.tar.gz" | awk '{print $1}')
else
  digest=$(shasum -a 256 "$work/standard.tar.gz" | awk '{print $1}')
fi
for FSFS_TEST_CASE in loader doctor wrong-model warn envelope failure loader-fail; do
  export FSFS_TEST_CASE
  cp "$work/incumbent" "$work/dest/fsfs"
  : >"$work/calls"
  status=0
  bash "$installer" --version v1.13.0 --quiet --offline --dest "$work/dest" \
    --artifact-url "$work/standard.tar.gz" --checksum "$digest" >"$work/output" 2>&1 || status=$?
  case "$FSFS_TEST_CASE" in
    loader|doctor)
      if [[ "$status" != 0 ]]; then cat "$work/output" >&2; exit 1; fi
      cmp "$work/dest/fsfs" "$work/candidate" ;;
    *)
      [[ "$status" != 0 ]]
      cmp "$work/dest/fsfs" "$work/incumbent" ;;
  esac
  case "$FSFS_TEST_CASE" in
    loader*) grep -Fxq 'download-models all-minilm-l6-v2 --verify-loader --offline' "$work/calls" ;;
    *)
      grep -Fxq 'download-models all-minilm-l6-v2 --verify --offline --format json' "$work/calls"
      grep -q '^doctor --offline --format json --index-dir ' "$work/calls" ;;
  esac
done
if [[ -s "$work/offline-policy-violations" ]]; then
  echo "Offline install launched these fsfs commands with online policy:" >&2
  cat "$work/offline-policy-violations" >&2
  exit 1
fi
echo "Native source and standard archive installs verified loader selection and incumbent preservation."
