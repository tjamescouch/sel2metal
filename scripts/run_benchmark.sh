#!/bin/sh
# Builds and runs the native sel2metal benchmark suite across all 29 sel benchmark cases,
# comparing sel2metal cold/warm timings and numerical answers against sel's published
# reference results ($SEL_REPO/examples/files/benchmark/results.json) without running Python.
set -eu

CDPATH="" cd -- "$(dirname -- "$0")/.."

make -j8 build/make_gallery build/gen_example_data check-closed
./build/gen_example_data

exec ./build/make_gallery bench "$@"
