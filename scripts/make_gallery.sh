#!/bin/sh
# Builds and runs the native sel2metal gallery generator over all 70 sel gallery examples,
# importing .sel sources live from $SEL_REPO without copying or running Python.
set -eu

CDPATH="" cd -- "$(dirname -- "$0")/.."

make -j8 build/make_gallery build/gen_example_data check-closed
./build/gen_example_data

exec ./build/make_gallery gallery "$@"
