#!/usr/bin/env bash
# Replay the native-only consumer with preinstalled, pinned artifacts.
set -euo pipefail
cd "$(dirname "$0")/.." || exit 1
features=native-runtime
if [[ $# == 1 && $1 == --durability ]]; then
    features+=,durability
elif [[ $# != 0 ]]; then
    echo 'usage: bash scripts/check_native_runtime.sh [--durability]' >&2
    exit 2
fi
profile=(--locked -p frankensearch --no-default-features --features "$features")
revision=${FRANKENSEARCH_REVISION:-$(git rev-parse HEAD 2>/dev/null || echo "untracked-snapshot")}
printf 'revision=%s target=%s features=%s\n' \
    "$revision" "$(rustc -vV | sed -n 's/^host: //p')" "$features"
echo "replay=bash scripts/check_native_runtime.sh $*"
sha256sum frankensearch/tests/native_runtime_feed.rs

tree=$(cargo tree "${profile[@]}" --edges normal,build --prefix none --format '{p} {f}')
if grep -Eq '^(rayon|rayon-core|rayon-cond|raptorq|tokenizers|fastembed|ort|ort-sys|onnxruntime|notify|onig|onig_sys|esaxx-rs|frankentorch-[^ ]+) v' <<< "$tree"; then
    echo "profile=failed models=unrun feed=unrun" >&2
    exit 1
fi
echo "profile=passed"
echo "rayon_dependency=absent"
echo "external_raptorq_dependency=absent"
echo "tokenizers_crate_dependency=absent"
if [[ -z ${MINILM_FIXTURE_DIR:-} || -z ${FRANKENSEARCH_RERANK_MODEL_DIR:-} ]]; then
    echo "models=unrun feed=unrun reason=missing-fixture-directories" >&2
    exit 2
fi
if output=$(cargo test "${profile[@]}" --test native_runtime_feed -- \
        --ignored --exact native_runtime_change_feed_parity --nocapture 2>&1) &&
        grep -q 'test result: ok. 1 passed' <<< "$output" &&
        { [[ $# == 0 ]] || grep -q '^RaptorQ corrupt=refused lost=2 duplicate=1 offset=22 reranked=2$' <<< "$output"; }; then
    grep -E 'MiniLM vectors=|MS MARCO case=|^RaptorQ |test result:' <<< "$output"
    echo 'consumer=passed global_rayon_pool=unused'
else
    # Avoid echoing full paths or inference inputs. The test prints numerical
    # observations immediately before the corresponding assertion.
    grep -E 'MiniLM vectors=|MS MARCO case=|^RaptorQ |test result:|^error(\[|:)' <<< "$output" || true
    if grep -q 'running 1 test' <<< "$output"; then
        echo 'consumer=failed' >&2
    else
        echo 'consumer=unrun reason=build-or-test-selection' >&2
    fi
    exit 1
fi
