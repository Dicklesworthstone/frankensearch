#!/usr/bin/env bash
# frankensearch quality gate — the CI replacement, run through `dsr quality --tool frankensearch`
# (configured in ~/.config/dsr/repos.d/frankensearch.yaml) or directly by hand.
#
# GitHub Actions is not used for this repository (owner decision 2026-09-01); every gate that
# used to live in .github/workflows/ci.yml that still matters runs here, on a real host, in
# one pass, and fails closed. Stages:
#
#   fmt        cargo fmt --check
#   product-eval  fsfs scoring, source identity and failure accounting. Set
#              FSFS_EVAL_BINARY to also exercise an installed offline product.
#   check      cargo check --workspace --all-targets
#   clippy     cargo clippy --workspace --all-targets -- -D warnings (pedantic+nursery lints),
#              then the facade crate again on --features hybrid (the product feature set)
#   cross      cargo check -p frankensearch-index --target x86_64-pc-windows-msvc — the
#              non-Unix compile guard for #42 (a unix-only import outside any cfg, and a
#              fallback platform module missing entry points the portable code calls). Needs
#              only the target's std, never a Windows host or a linker. Override the triple
#              with QUALITY_GATE_CROSS_TARGET.
#   tests      unit and integration test binaries for every crate except the gauntlet harness
#              and fsfs (the fsfs stage runs all of its test binaries); integration suites
#              that no stage ran went red unnoticed (the bd-ctzo activation census)
#   proxy      downloader and hosted-API regressions with both optional HTTP features;
#              includes real CONNECT/SOCKS/TLS, bypass, redirect and credential checks
#   installer  installer contract, proxy-environment propagation and signed-archive policy;
#              staged DSR artifact and executable-proxy runner fixtures (no candidate execution)
#   quill      native Quill + pinned Tantivy witness, validator negatives and typed replay;
#              complete all-feature Cargo inventory, 90s execution budget after compilation
#   quill-full default + all-feature gauntlet binaries, unchanged nonignored workloads;
#              explicit release/conformance lane (slow evidence assembly included)
#   quill-probes bounded lane plus real zero-selection, missing-oracle, timeout and
#              missing-terminal negative probes; required when changing this test driver
#   fsfs       every fsfs test binary buildable on the default feature set
#   facade     the library crate's integration tests on the product feature set (`hybrid`:
#              potion + MiniLM loaders + Quill), including the real-model two-tier lane
#              (IndexBuilder + TwoTierSearcher yield INITIAL then REFINED through the public
#              API) which is hard-required when the registered models are present, plus
#              the facade doctests, which compile the README's Rust blocks
#   examples   frankensearch/examples/run_all.sh (the validate_* e2e scripts + bench_quick);
#              opt-in via QUALITY_GATE_STAGES because it compiles and runs four examples
#              (~2.5 min debug)
#   perf       the library two-tier latency/index-cost receipt (frankensearch/tests/
#              latency_receipt.rs) on --release with the registered models: 1,000-document
#              corpus, 50 timed queries, p50/p95/p99 per phase, written to
#              docs/evidence/perf/library-two-tier-latency-<date>-<host>.json (override with
#              QUALITY_GATE_PERF_RECEIPT_OUT). Opt-in: it builds the facade in release
#              and takes minutes; commit the receipt it writes.
#   e2e        real-model quickstart and recovery through the CLI when the registered
#              models are present; otherwise a typed SKIP that still fails the gate
#              unless QUALITY_GATE_ALLOW_MODEL_SKIP=1
#   quickstart scripts/check_fsfs_executable_quickstart.sh against the freshly built binary
#   lite       the model-free `--no-default-features` binary (every musl and Intel macOS
#              release asset) indexes, searches and deletes lexically from a pristine
#              home; it shipped through 1.12.1 unable to index or search (bd-636yz).
#              It also appends and compacts on the complete-generation layout, which
#              it could index but not search through 1.12.3
#
# Environment:
#   QUALITY_GATE_STAGES        comma list to run (default: stock stages plus quill;
#                              examples, perf, quill-full and quill-probes are opt-in)
#   QUALITY_GATE_MODEL_DIR     registered model cache (default: ~/.local/share/frankensearch/models)
#   QUALITY_GATE_ALLOW_MODEL_SKIP=1  let the e2e stage SKIP instead of FAIL when models are absent
#   QUALITY_GATE_CROSS_TARGET  triple for the cross stage (default x86_64-pc-windows-msvc)
#   QUALITY_GATE_ALLOW_CROSS_SKIP=1  let the cross stage SKIP when that target's std is absent
#   CARGO_BUILD_JOBS           forwarded to cargo (default 16)
#   RCH_REQUIRE_REMOTE         on a managed native gate host, set to 0 to allow local Cargo
#
# The rch compile-offload hook on the dev fleet is bypassed here on purpose: a gate must run
# on the host it reports for.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-16}"
export CARGO_TERM_COLOR="${CARGO_TERM_COLOR:-never}"
MODEL_DIR="${QUALITY_GATE_MODEL_DIR:-$HOME/.local/share/frankensearch/models}"
STAGES="${QUALITY_GATE_STAGES:-fmt,product-eval,check,clippy,cross,tests,proxy,installer,quill,fsfs,facade,e2e,quickstart,lite}"
IFS=',' read -ra selected_stages <<< "$STAGES"
for stage in "${selected_stages[@]}"; do
  case "$stage" in
    fmt|product-eval|check|clippy|cross|tests|proxy|installer|quill|quill-full|quill-probes|fsfs|facade|examples|perf|e2e|quickstart|lite) ;;
    *) printf '[quality-gate] FAIL unknown stage: %s\n' "$stage" >&2; exit 2 ;;
  esac
done
case "$STAGES" in
  ,*|*,|*,,*) echo '[quality-gate] FAIL empty stage name' >&2; exit 2 ;;
esac
# Non-Unix compile guard target (#42). Overridable so the same stage can prove
# any other host triple the index crate claims to build for.
CROSS_TARGET="${QUALITY_GATE_CROSS_TARGET:-x86_64-pc-windows-msvc}"

# AF_UNIX socket paths are capped at ~107 bytes; the daemon tests need a short runtime dir.
if [ -z "${XDG_RUNTIME_DIR:-}" ] || [ ! -d "${XDG_RUNTIME_DIR:-/nonexistent}" ]; then
  export XDG_RUNTIME_DIR="/tmp/fsfs-gate-$$"
  mkdir -p "$XDG_RUNTIME_DIR"
fi
export TMPDIR="${TMPDIR:-/tmp}"

started=$(date -u +%FT%TZ)
failures=()
pass() { printf '[quality-gate] PASS %-10s %s\n' "$1" "$2"; }
fail() { printf '[quality-gate] FAIL %-10s %s\n' "$1" "$2"; failures+=("$1"); }
skip() { printf '[quality-gate] SKIP %-10s %s\n' "$1" "$2"; }
want() { case ",$STAGES," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }

run_stage() {
  local name="$1"; shift
  local t0=$SECONDS
  if "$@"; then pass "$name" "($((SECONDS - t0))s)"; else fail "$name" "($((SECONDS - t0))s): $*"; fi
}

echo "[quality-gate] repo=$REPO_ROOT rev=$(git rev-parse --short HEAD) dirty=$(git status --porcelain | wc -l | tr -d ' ') started=$started host=$(hostname)"

# Formatting requires no compilation. Let the host's normal Cargo policy
# handle it, including on remote-only clients that reject build bypasses.
# cargo-fmt on the pinned nightly reports success for a signalled child.
if want fmt; then
  run_stage fmt env FRANKENSEARCH_RUSTFMT="${RUSTFMT:-rustfmt}" \
    RUSTFMT="$REPO_ROOT/scripts/checked-rustfmt.sh" cargo fmt --check
fi

if want product-eval; then
  run_stage product-eval env FRANKENSEARCH_MODEL_DIR="$MODEL_DIR" \
    python3 -B docs/quality_harness/test_fsfs_product_eval.py -v
fi

# Keep every compilation and test on the registered gate host.
export RCH_DISABLE=1
export RCH_CARGO_WRAPPER_BYPASS=1
want check     && run_stage check  cargo check --locked --workspace --all-targets
want clippy    && run_stage clippy cargo clippy --locked --workspace --all-targets -- -D warnings
# The facade's product feature set (loaders + Quill) is what users build; it was never linted
# until bd-fhy2j, and its future-Send analysis needs the crate's raised recursion limit.
want clippy    && run_stage clippy-hybrid cargo clippy --locked -p frankensearch --features hybrid --all-targets -- -D warnings
# Workspace defaults and the facade's hybrid profile do not enable hosted APIs.
# Keep their optional proxy transport and security checks in the same release gate.
want clippy    && run_stage clippy-proxy cargo clippy --locked -p frankensearch-embed --features download,api --all-targets -- -D warnings

# Cross-target compile guard (#42). The generation-root work landed a
# `use std::os::unix::…` outside any cfg and a fallback platform module missing
# three entry points the platform-independent publisher calls, so v1.8.0 failed
# to compile for x86_64-pc-windows-msvc with ten name/type-resolution errors.
# Every one of them is caught by a plain `cargo check` against the target from
# any host — no Windows machine, and no linker, required.
if want cross; then
  if ! rustup target list --installed 2>/dev/null | grep -qx "$CROSS_TARGET"; then
    rustup target add "$CROSS_TARGET" >/dev/null 2>&1 || true
  fi
  if rustup target list --installed 2>/dev/null | grep -qx "$CROSS_TARGET"; then
    run_stage cross cargo check --locked -p frankensearch-index --target "$CROSS_TARGET"
  elif [ "${QUALITY_GATE_ALLOW_CROSS_SKIP:-0}" = "1" ]; then
    skip cross "std for $CROSS_TARGET is not installed (allowed by QUALITY_GATE_ALLOW_CROSS_SKIP=1)"
  else
    fail cross "std for $CROSS_TARGET is not installed; run 'rustup target add $CROSS_TARGET' or set QUALITY_GATE_ALLOW_CROSS_SKIP=1"
  fi
fi

want tests     && run_stage tests  cargo test --locked --workspace --tests --exclude frankensearch-quill-gauntlet --exclude frankensearch-fsfs
want proxy     && run_stage proxy cargo test --locked -p frankensearch-embed --features download,api
want installer && run_stage installer bash scripts/check_fsfs_packaging_release_install_contract.sh --mode installer
want installer && run_stage installer-dsr bash scripts/check_fsfs_packaging_release_install_contract.sh --mode dsr-tests
want installer && run_stage installer-proxy bash scripts/check_fsfs_packaging_release_install_contract.sh --mode proxy-binary-tests
want quill     && run_stage quill python3 scripts/check_quill_correctness.py
want quill-full && run_stage quill-full python3 scripts/check_quill_correctness.py --full
want quill-probes && run_stage quill-probes python3 scripts/check_quill_correctness.py --probes
want fsfs      && run_stage fsfs   cargo test --locked -p frankensearch-fsfs --tests

# The library crate's own integration tests on the product feature set. With the registered
# models present the real-model two-tier lane is REQUIRED (it panics instead of skipping), so a
# green stage means the public API actually served INITIAL then REFINED with potion + MiniLM.
if want facade; then
  if [ -d "$MODEL_DIR/potion-multilingual-128M" ] && [ -d "$MODEL_DIR/all-MiniLM-L6-v2" ]; then
    run_stage facade env FRANKENSEARCH_MODEL_DIR="$MODEL_DIR" FRANKENSEARCH_REQUIRE_SEMANTIC_E2E=1 \
      cargo test --locked -p frankensearch --tests --features hybrid
  elif [ "${QUALITY_GATE_ALLOW_MODEL_SKIP:-0}" = "1" ]; then
    skip facade "real-model lane skipped: registered models absent under $MODEL_DIR (allowed by QUALITY_GATE_ALLOW_MODEL_SKIP=1)"
    run_stage facade env FRANKENSEARCH_MODEL_DIR="$MODEL_DIR" \
      cargo test --locked -p frankensearch --tests --features hybrid
  else
    fail facade "registered models absent under $MODEL_DIR; run scripts/rch-ensure-deps.sh --models-only or set QUALITY_GATE_ALLOW_MODEL_SKIP=1"
  fi
  # The crate docs and README Rust blocks compile as doctests (README via a cfg(doctest)
  # include in frankensearch/src/lib.rs). The 2026-09-01 reality check found the README
  # quickstart importing a removed trait unnoticed because nothing compiled it. `no_run`
  # blocks compile only, so this needs no models.
  run_stage facade-doc cargo test --locked -p frankensearch --features hybrid --doc
fi

if want examples; then
  run_stage examples env FRANKENSEARCH_MODEL_DIR="$MODEL_DIR" frankensearch/examples/run_all.sh
fi

# Release-profile latency/index-cost receipt for the library two-tier path. The lane refuses a
# hash-only stack, so it needs the registered models; the JSON it writes is the evidence the
# README's envelope rows cite, and is meant to be committed.
if want perf; then
  if [ -d "$MODEL_DIR/all-MiniLM-L6-v2" ]; then
    perf_out="${QUALITY_GATE_PERF_RECEIPT_OUT:-docs/evidence/perf/library-two-tier-latency-$(date -u +%Y%m%d)-$(hostname).json}"
    # cargo runs the test with the PACKAGE directory as cwd, so a relative
    # receipt path would land under frankensearch/ instead of the repo root.
    case "$perf_out" in /*) ;; *) perf_out="$REPO_ROOT/$perf_out" ;; esac
    run_stage perf env FRANKENSEARCH_MODEL_DIR="$MODEL_DIR" FRANKENSEARCH_PERF_RECEIPT=1 \
      FRANKENSEARCH_PERF_RECEIPT_OUT="$perf_out" \
      cargo test --locked --release -p frankensearch --features hybrid --test latency_receipt -- --nocapture
    echo "[quality-gate] perf receipt: $perf_out"
    # The product half: the fsfs binary's own index cost, cold start, and daemon-served
    # query latency (plus the rerank series), written beside the library receipt.
    perf_fsfs_out="${QUALITY_GATE_PERF_FSFS_RECEIPT_OUT:-docs/evidence/perf/fsfs-latency-$(date -u +%Y%m%d)-$(hostname).json}"
    case "$perf_fsfs_out" in /*) ;; *) perf_fsfs_out="$REPO_ROOT/$perf_fsfs_out" ;; esac
    run_stage perf-fsfs env FRANKENSEARCH_MODEL_DIR="$MODEL_DIR" FRANKENSEARCH_PERF_RECEIPT=1 \
      FRANKENSEARCH_PERF_RECEIPT_OUT="$perf_fsfs_out" \
      cargo test --locked --release -p frankensearch-fsfs --test fsfs_latency_receipt -- --nocapture
    echo "[quality-gate] perf-fsfs receipt: $perf_fsfs_out"
  else
    fail perf "registered models absent under $MODEL_DIR; the latency receipt needs potion + MiniLM"
  fi
fi

if want e2e; then
  if [ -d "$MODEL_DIR/potion-multilingual-128M" ] && [ -d "$MODEL_DIR/all-MiniLM-L6-v2" ]; then
    run_stage e2e env FSFS_DEFAULT_E2E_MODEL_DIR="$MODEL_DIR" \
      FRANKENSEARCH_RECOVERY_E2E_MODEL_DIR="$MODEL_DIR" FRANKENSEARCH_REQUIRE_SEMANTIC_E2E=1 \
      cargo test --locked -p frankensearch-fsfs --test default_build_quickstart --test recovery_cli -- --include-ignored
  elif [ "${QUALITY_GATE_ALLOW_MODEL_SKIP:-0}" = "1" ]; then
    skip e2e "registered models absent under $MODEL_DIR (allowed by QUALITY_GATE_ALLOW_MODEL_SKIP=1)"
  else
    fail e2e "base model directories missing under $MODEL_DIR; see the README Quality Gate setup to install and verify Potion, ONNX MiniLM, native MiniLM and multilingual MiniLM"
  fi
fi

if want quickstart; then
  run_stage quickstart env FRANKENSEARCH_MODEL_DIR="$MODEL_DIR" scripts/check_fsfs_executable_quickstart.sh --negative-probes --require-source --keep-artifacts
fi

# Last: its --no-default-features build relinks target/debug/fsfs, which the stages
# above build with the default features.
lite_smoke() {
  local work target out
  target="${CARGO_TARGET_DIR:-$REPO_ROOT/target}"
  cargo build --locked -p frankensearch-fsfs --no-default-features --bin fsfs || return 1
  work="$(mktemp -d "$TMPDIR/fsfs-lite-gate.XXXXXX")" || return 1
  mkdir -p "$work/home" "$work/rt" "$work/proj/src"
  cp "$target/debug/fsfs" "$work/fsfs"
  printf 'pub fn quokka_marker() -> u8 { 7 }\n' >"$work/proj/src/lib.rs"
  printf 'Wombat notes about nothing in particular.\n' >"$work/proj/README.md"
  # The legacy layout: only a build chooses it, later commands follow the disk.
  if ! out="$(cd "$work/proj" && env -i HOME="$work/home" PATH=/usr/bin:/bin TMPDIR="$TMPDIR" \
      XDG_RUNTIME_DIR="$work/rt" FSFS_COMPLETE_GENERATIONS=0 "$work/fsfs" index . --format json 2>&1)" \
    || ! printf '%s' "$out" | python3 -c 'import json,sys
d = json.load(sys.stdin)["data"]
sys.exit(not (d["generation_complete"] and d["indexed_files"] == 2 and d["vector_generation"] is None))'; then
    printf 'lite index failed:\n%s\n' "$out"
    return 1
  fi
  if ! out="$(cd "$work/proj" && env -i HOME="$work/home" PATH=/usr/bin:/bin TMPDIR="$TMPDIR" \
      XDG_RUNTIME_DIR="$work/rt" "$work/fsfs" search quokka --no-daemon --format json 2>&1)" \
    || ! printf '%s' "$out" | python3 -c 'import json,sys
d = json.load(sys.stdin)["data"]
sys.exit(not (d["skip_reason"] == "lexical_only" and d["hits"] and d["hits"][0]["path"] == "src/lib.rs"))'; then
    printf 'lite search failed:\n%s\n' "$out"
    return 1
  fi
  if ! out="$(cd "$work/proj" && env -i HOME="$work/home" PATH=/usr/bin:/bin TMPDIR="$TMPDIR" \
      XDG_RUNTIME_DIR="$work/rt" "$work/fsfs" delete src/lib.rs --format json 2>&1)"; then
    printf 'lite delete failed:\n%s\n' "$out"
    return 1
  fi
  if ! out="$(cd "$work/proj" && env -i HOME="$work/home" PATH=/usr/bin:/bin TMPDIR="$TMPDIR" \
      XDG_RUNTIME_DIR="$work/rt" "$work/fsfs" search quokka --no-daemon --format json 2>&1)" \
    || ! printf '%s' "$out" | python3 -c 'import json,sys
d = json.load(sys.stdin)["data"]
sys.exit(bool(d["hits"]))'; then
    printf 'lite search after delete still matched:\n%s\n' "$out"
    return 1
  fi
  # The complete-generation layout: through 1.12.3 a lite build indexed into it,
  # but search and compact refused the generation for its missing vector tier
  # and append-batch for its missing embedder.
  lite_complete() {
    (cd "$work/proj" && env -i HOME="$work/home" PATH=/usr/bin:/bin TMPDIR="$TMPDIR" \
      XDG_RUNTIME_DIR="$work/rt" FSFS_COMPLETE_GENERATIONS=1 \
      "$work/fsfs" "$@" --index-dir "$work/store" --format json 2>&1)
  }
  if ! out="$(lite_complete index .)" \
    || ! printf '%s' "$out" | python3 -c 'import json,sys
d = json.load(sys.stdin)["data"]
sys.exit(not (d["publication"] == "durable" and d["indexed_files"] == 2 and d["vector_generation"] is None))'; then
    printf 'lite complete-generation index failed:\n%s\n' "$out"
    return 1
  fi
  if ! out="$(lite_complete search quokka --no-daemon)" \
    || ! printf '%s' "$out" | python3 -c 'import json,sys
d = json.load(sys.stdin)["data"]
sys.exit(not (d["skip_reason"] == "lexical_only" and d["hits"] and d["hits"][0]["path"] == "src/lib.rs"))'; then
    printf 'lite complete-generation search failed:\n%s\n' "$out"
    return 1
  fi
  printf '%s\n' '{"id":"notes/kiwi.md","text":"Kiwi birds cannot fly."}' >"$work/append.jsonl"
  if ! out="$(lite_complete append-batch --file "$work/append.jsonl")" \
    || ! out="$(lite_complete search kiwi --no-daemon)" \
    || ! printf '%s' "$out" | python3 -c 'import json,sys
d = json.load(sys.stdin)["data"]
sys.exit(not (d["hits"] and d["hits"][0]["path"] == "notes/kiwi.md"))'; then
    printf 'lite complete-generation append-batch failed:\n%s\n' "$out"
    return 1
  fi
  if ! out="$(lite_complete compact)" \
    || ! printf '%s' "$out" | python3 -c 'import json,sys
d = json.load(sys.stdin)["data"]
sys.exit(not (d["lexical_only"] and not d["generation_changed"]))'; then
    printf 'lite complete-generation compact failed:\n%s\n' "$out"
    return 1
  fi
  if ! out="$(lite_complete delete src/lib.rs)"; then
    printf 'lite complete-generation delete failed:\n%s\n' "$out"
    return 1
  fi
  if ! out="$(lite_complete search quokka --no-daemon)" \
    || ! printf '%s' "$out" | python3 -c 'import json,sys
d = json.load(sys.stdin)["data"]
sys.exit(bool(d["hits"]))'; then
    printf 'lite complete-generation search after delete still matched:\n%s\n' "$out"
    return 1
  fi
  # Retain the corpus, indexes and executable for inspection. Repository policy
  # requires explicit permission before deleting even temporary test artifacts.
  printf '[quality-gate] lite artifacts: %s\n' "$work"
}
if want lite; then
  run_stage lite lite_smoke
fi

echo "[quality-gate] finished=$(date -u +%FT%TZ) failures=${#failures[@]}"
if [ "${#failures[@]}" -ne 0 ]; then
  printf '[quality-gate] FAILED stages: %s\n' "${failures[*]}"
  exit 1
fi
echo "[quality-gate] OK"
