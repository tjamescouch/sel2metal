#!/bin/sh
# Emits WGSL for every program given (examples/*.sel by default) and has a
# WGSL compiler check each module: naga, the one browsers' WebGPU is built on
# in Firefox, and the reference validator outside a browser.
#
#   sh scripts/check_wgsl_compile.sh [file.sel ...]
#   BIN=build-portable/sel2metal  the sel2metal to use (default build/sel2metal)
#   NAGA=/path/to/naga            the validator (default: naga on the PATH)
#   WGSL_REQUIRE_NAGA=1           fail if there is no validator; without it
#                                 the modules are emitted and only counted
#
# A program sel2metal refuses (a discrete unknown, a file it cannot read) is
# listed with the reason, not counted as a failure: that refusal is not the
# WGSL emitter's. Anything else that stops a module being emitted or
# validated is a failure.
set -eu

BIN=${BIN:-build/sel2metal}
NAGA=${NAGA:-$(command -v naga || true)}
OUT=${TMPDIR:-/tmp}/sel2metal-wgsl.$$
mkdir -p "$OUT"
trap 'rm -r "$OUT"' EXIT

if [ -z "$NAGA" ]; then
  if [ "${WGSL_REQUIRE_NAGA:-0}" = "1" ]; then
    echo "check-wgsl: FAIL: no naga found (cargo install naga-cli)" >&2
    exit 1
  fi
  echo "check-wgsl: no naga found; modules are emitted but not compiled"
fi

[ "$#" -gt 0 ] || set -- examples/*.sel
emitted=0
refused=0
failed=0
for f in "$@"; do
  n=$((emitted + refused + failed))
  name=$n-$(basename "$f" .sel)
  if "$BIN" emit "$f" --target wgsl -o "$OUT/$name.wgsl" 2> "$OUT/$name.err"; then
    emitted=$((emitted + 1))
    if [ -n "$NAGA" ] && ! "$NAGA" "$OUT/$name.wgsl" > "$OUT/$name.naga" 2>&1; then
      echo "  FAIL     $f: naga rejects the module" >&2
      head -20 "$OUT/$name.naga" >&2
      failed=$((failed + 1))
    else
      echo "  pass     $f ($(grep -c '^@compute' "$OUT/$name.wgsl") kernels)"
    fi
  elif grep -q '^refused: ' "$OUT/$name.err"; then
    echo "  refused  $f: $(sed 's/^refused: //' "$OUT/$name.err")"
    refused=$((refused + 1))
  else
    echo "  FAIL     $f: $(head -1 "$OUT/$name.err")" >&2
    failed=$((failed + 1))
  fi
done

echo "check-wgsl: $emitted emitted, $refused refused, $failed failed"
[ "$failed" -eq 0 ] && [ "$emitted" -gt 0 ]
