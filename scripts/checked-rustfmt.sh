#!/usr/bin/env bash
# cargo-fmt treats a missing exit code as success on nightly-2026-08-31.
# Wait for rustfmt here so a signal becomes an ordinary nonzero exit code.
set -u
"${FRANKENSEARCH_RUSTFMT:-rustfmt}" "$@"
status=$?
if (( status >= 128 )); then
  printf '[quality-gate] rustfmt interrupted (status %d)\n' "$status" >&2
fi
exit "$status"
