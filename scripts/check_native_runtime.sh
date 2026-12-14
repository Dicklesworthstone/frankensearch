#!/usr/bin/env bash
# Replay the native-only consumer with preinstalled, pinned artifacts.
set -euo pipefail
cd "$(dirname "$0")/.."
profile=(--locked -p frankensearch --no-default-features --features native-runtime)
printf 'revision=%s target=%s features=native-runtime\n' \
    "$(git rev-parse HEAD)" "$(rustc -vV | sed -n 's/^host: //p')"
echo "replay=bash scripts/check_native_runtime.sh"
sha256sum frankensearch/tests/native_runtime_feed.rs

tree=$(cargo tree "${profile[@]}" --edges normal,build --prefix none --format '{p} {f}')
if grep -Eq '^(fastembed|ort|ort-sys|onnxruntime|notify|onig|onig_sys|frankentorch-[^ ]+) v' <<< "$tree" ||
    ! grep -Eq '^tokenizers v[^ ]+ fancy-regex( |$)' <<< "$tree"; then
    echo "profile=failed models=unrun feed=unrun" >&2
    exit 1
fi
echo "profile=passed"
if [[ -z ${MINILM_FIXTURE_DIR:-} || -z ${FRANKENSEARCH_RERANK_MODEL_DIR:-} ]]; then
    echo "models=unrun feed=unrun reason=missing-fixture-directories" >&2
    exit 2
fi
if output=$(cargo test "${profile[@]}" --test native_runtime_feed -- \
        --ignored --exact native_runtime_change_feed_parity --nocapture 2>&1) &&
        grep -q 'test result: ok. 1 passed' <<< "$output"; then
    grep -E 'MiniLM vectors=|MS MARCO case=|test result:' <<< "$output"
    echo 'consumer=passed'
else
    # Avoid echoing full paths or inference inputs. The test prints numerical
    # observations immediately before the corresponding assertion.
    grep -E 'MiniLM vectors=|MS MARCO case=|test result:|^error(\[|:)' <<< "$output" || true
    if grep -q 'running 1 test' <<< "$output"; then
        echo 'consumer=failed' >&2
    else
        echo 'consumer=unrun reason=build-or-test-selection' >&2
    fi
    exit 1
fi
