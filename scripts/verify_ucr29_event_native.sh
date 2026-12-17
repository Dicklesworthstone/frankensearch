#!/usr/bin/env bash
# Reproducible verification harness for UCR-29 (event-driven native embedding,
# reranking, bounded caller-owned CPU execution, pure-Rust tokenization, and
# asupersync RaptorQ durability without Rayon, ONNX, or file watchers).
set -euo pipefail
cd "$(dirname "$0")/.." || exit 1

require_models=0
while (($# > 0)); do
    case "$1" in
        --require-models)
            require_models=1
            shift
            ;;
        -h|--help)
            cat <<'EOF'
usage: bash scripts/verify_ucr29_event_native.sh [--require-models]

Environment (optional unless --require-models is passed):
  MINILM_FIXTURE_DIR               Path to pinned all-MiniLM-L6-v2 native bundle
  FRANKENSEARCH_RERANK_MODEL_DIR   Path to pinned ms-marco-MiniLM-L-6-v2 bundle
EOF
            exit 0
            ;;
        *)
            echo "unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

revision=${FRANKENSEARCH_REVISION:-$(git rev-parse HEAD 2>/dev/null || echo "untracked-snapshot")}
target=$(rustc -vV | sed -n 's/^host: //p')
forbidden_re='^(rayon|rayon-core|rayon-cond|raptorq|tokenizers|fastembed|ort|ort-sys|onnxruntime|notify|onig|onig_sys|esaxx-rs|frankentorch-[^ ]+) v'

gate_passed=0
gate_failed=0
gate_unrun=0

printf '=== UCR-29 Verification Header ===\n'
printf 'revision=%s\n' "$revision"
printf 'target=%s\n' "$target"
printf 'feature_sets=native-runtime;native-runtime,durability\n'
printf 'command=bash scripts/verify_ucr29_event_native.sh%s\n' \
    "$([[ $require_models -eq 1 ]] && printf ' --require-models' || true)"

check_tree_profile() {
    local features="$1"
    local tree forbidden asupersync_count
    tree=$(cargo tree --locked -p frankensearch --no-default-features --features "$features" \
        --edges normal,build --prefix none --format '{p} {f}')
    forbidden=$(grep -E "$forbidden_re" <<< "$tree" || true)
    asupersync_count=$(grep -E '^asupersync v' <<< "$tree" | awk '{print $2}' | sort -u | wc -l | tr -d ' ')
    if [[ -n "$forbidden" || "$asupersync_count" != "1" ]]; then
        printf 'gate=cargo_tree[%s] status=failed asupersync_versions=%s\n' "$features" "$asupersync_count" >&2
        if [[ -n "$forbidden" ]]; then
            printf 'forbidden_dependencies:\n%s\n' "$forbidden" >&2
        fi
        gate_failed=$((gate_failed + 1))
        return 1
    fi
    printf 'gate=cargo_tree[%s] status=passed forbidden=0 asupersync_versions=%s\n' \
        "$features" "$asupersync_count"
    gate_passed=$((gate_passed + 1))
}

printf '\n=== Gate 1: Dependency Closure (cargo tree --locked --edges normal,build) ===\n'
check_tree_profile "native-runtime"
check_tree_profile "native-runtime,durability"

printf '\n=== Gate 2: Focused Unit & Public-Boundary Qualification Tests ===\n'
if cargo test --locked -p frankensearch-durability --lib; then
    printf 'gate=durability_asupersync_raptorq_lib status=passed\n'
    gate_passed=$((gate_passed + 1))
else
    printf 'gate=durability_asupersync_raptorq_lib status=failed\n' >&2
    gate_failed=$((gate_failed + 1))
fi

if cargo test --locked -p frankensearch-rerank --no-default-features --features native-runtime --lib; then
    printf 'gate=rerank_native_runtime_lib status=passed\n'
    gate_passed=$((gate_passed + 1))
else
    printf 'gate=rerank_native_runtime_lib status=failed\n' >&2
    gate_failed=$((gate_failed + 1))
fi

if cargo test --locked -p frankensearch --no-default-features --features native-runtime \
    --test ucr29_event_native_qualification; then
    printf 'gate=qualification[native-runtime] status=passed\n'
    gate_passed=$((gate_passed + 1))
else
    printf 'gate=qualification[native-runtime] status=failed\n' >&2
    gate_failed=$((gate_failed + 1))
fi

if cargo test --locked -p frankensearch --no-default-features --features native-runtime,durability \
    --test ucr29_event_native_qualification; then
    printf 'gate=qualification[native-runtime,durability] status=passed\n'
    gate_passed=$((gate_passed + 1))
else
    printf 'gate=qualification[native-runtime,durability] status=failed\n' >&2
    gate_failed=$((gate_failed + 1))
fi

printf '\n=== Gate 3: Public-Interface Consumer Example (Positive Run) ===\n'
consumer_cmd=(
    cargo run --locked -q -p frankensearch --no-default-features
    --features "native-runtime,durability" --example ucr29_event_native_consumer --
    --revision "$revision"
    --target "$target"
    --command "cargo run --locked -p frankensearch --no-default-features --features native-runtime,durability --example ucr29_event_native_consumer"
)
if [[ $require_models -eq 1 ]]; then
    consumer_cmd+=(--require-models)
fi
if consumer_json=$("${consumer_cmd[@]}"); then
    printf '%s\n' "$consumer_json"
    printf 'gate=consumer_positive status=passed\n'
    gate_passed=$((gate_passed + 1))
else
    printf '%s\n' "$consumer_json" >&2
    printf 'gate=consumer_positive status=failed\n' >&2
    gate_failed=$((gate_failed + 1))
fi

printf '\n=== Gate 4: Failing Controls (Expected Non-Zero + first_divergence) ===\n'
run_failing_control() {
    local mode="$1"
    local rc=0
    local out=""
    set +e
    out=$(cargo run --locked -q -p frankensearch --no-default-features \
        --features native-runtime,durability --example ucr29_event_native_consumer -- \
        --revision "$revision" \
        --target "$target" \
        --command "cargo run --locked -p frankensearch --no-default-features --features native-runtime,durability --example ucr29_event_native_consumer -- --failing-control $mode" \
        --failing-control "$mode")
    rc=$?
    set -e
    if [[ $rc -ne 0 ]] && grep -q '"first_divergence": {' <<< "$out"; then
        printf 'gate=failing_control[%s] status=passed exit_code=%d first_divergence=detected\n' "$mode" "$rc"
        printf '%s\n' "$out"
        gate_passed=$((gate_passed + 1))
    else
        printf 'gate=failing_control[%s] status=failed exit_code=%d\n' "$mode" "$rc" >&2
        printf '%s\n' "$out" >&2
        gate_failed=$((gate_failed + 1))
    fi
}

run_failing_control "corrupt-feed-offset"
run_failing_control "corrupt-raptorq"
if [[ -n "${FRANKENSEARCH_RERANK_MODEL_DIR:-}" ]]; then
    run_failing_control "corrupt-logit"
else
    printf 'gate=failing_control[corrupt-logit] status=unrun reason=missing-rerank-model-dir\n'
    gate_unrun=$((gate_unrun + 1))
fi

printf '\n=== Gate 5: Single-Process Real-Model Feed + Virgin Rayon Global Pool Check ===\n'
if [[ -n "${MINILM_FIXTURE_DIR:-}" && -n "${FRANKENSEARCH_RERANK_MODEL_DIR:-}" ]]; then
    if cargo test --locked -p frankensearch --no-default-features --features native-runtime,durability \
        --test native_runtime_feed -- --ignored --exact native_runtime_change_feed_parity --nocapture; then
        printf 'gate=native_runtime_feed_real_models status=passed\n'
        gate_passed=$((gate_passed + 1))
    else
        printf 'gate=native_runtime_feed_real_models status=failed\n' >&2
        gate_failed=$((gate_failed + 1))
    fi
elif [[ $require_models -eq 1 ]]; then
    printf 'gate=native_runtime_feed_real_models status=failed reason=missing-model-fixture-dirs\n' >&2
    gate_failed=$((gate_failed + 1))
else
    printf 'gate=native_runtime_feed_real_models status=unrun reason=missing-model-fixture-dirs\n'
    gate_unrun=$((gate_unrun + 1))
fi

printf '\n=== UCR-29 Verification Summary ===\n'
printf 'revision=%s target=%s passed=%d failed=%d unrun=%d\n' \
    "$revision" "$target" "$gate_passed" "$gate_failed" "$gate_unrun"

if [[ $gate_failed -gt 0 ]]; then
    exit 1
fi
