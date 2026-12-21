#!/bin/sh
# Builds and runs the native sel2metal gallery generator over all 70 sel gallery examples,
# importing .sel sources live from $SEL_REPO without copying or running Python.
set -eu

CDPATH="" cd -- "$(dirname -- "$0")/.."

B="${BUILD:-build}"
make -j8 FORCE_GPU="${FORCE_GPU:-}" "$B/make_gallery" "$B/gen_example_data" check-closed
"./$B/gen_example_data"

exec "./$B/make_gallery" gallery "$@"
