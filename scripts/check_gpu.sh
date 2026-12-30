#!/bin/sh
# Does this machine have a GPU that sel2metal can compute on? Asked of the
# device itself: a kernel runs on it, and its answer has to be right.
#
#   sh scripts/check_gpu.sh build/sel2metal metal-df64
#
# Exit 0: it ran there. Exit 1: it did not, with the reason. A caller must not
# read exit 1 as leave to skip the GPU tests and pass.
set -u
bin=${1:?usage: check_gpu.sh <sel2metal> <backend>}
backend=${2:?usage: check_gpu.sh <sel2metal> <backend>}
dir=$(mktemp -d) || exit 1
trap 'rm -r "$dir"' EXIT

# 0 + 2 + ... + 126 = 4032, exact in float32
printf 'x[i: 0..63] = 2*i\ny = +[i: 0..63] x[i]\n' > "$dir/probe.sel"
if ! "$bin" run "$dir/probe.sel" y --backend "$backend" > "$dir/out" 2>&1; then
  echo "NO USABLE GPU: $backend did not run" >&2
  cat "$dir/out" >&2
  exit 1
fi
if ! grep -Eq "backend: \"?$backend \(" "$dir/out"; then
  echo "NO USABLE GPU: asked for $backend, and something else answered" >&2
  cat "$dir/out" >&2
  exit 1
fi
if ! grep -Eq '^ *y *= *4032(\.0*)?$' "$dir/out"; then
  echo "NO USABLE GPU: $backend gave a wrong sum, expected 4032" >&2
  cat "$dir/out" >&2
  exit 1
fi
sed -n 's/.*backend: "*\([^")]*)\).*/usable GPU: \1/p' "$dir/out"
