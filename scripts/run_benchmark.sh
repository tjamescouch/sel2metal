#!/bin/sh
# Builds and runs the native sel2metal benchmark suite across all of sel's benchmark cases,
# comparing sel2metal cold/warm timings and numerical answers against sel's published
# reference results ($SEL_REPO/examples/files/benchmark/results.json) without running Python.
set -eu

CDPATH="" cd -- "$(dirname -- "$0")/.."

B="${BUILD:-build}"
make -j8 FORCE_GPU="${FORCE_GPU:-}" "$B/make_gallery" "$B/gen_example_data" check-closed
"./$B/gen_example_data"

exec "./$B/make_gallery" bench "$@"
