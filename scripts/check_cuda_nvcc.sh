#!/bin/sh
# Emit standalone CUDA (.cu) shaders across local + sibling sel examples in
# f64, f32, and df64, and compile every one to PTX with NVIDIA's nvcc.
set -eu

BIN="${BIN:-./build-portable/sel2metal}"
NVCC="${NVCC:-nvcc}"
CUDA_ARCH="${CUDA_ARCH:-sm_80}"
TMPDIR_CU="$(mktemp -d)"
trap 'rm -rf "$TMPDIR_CU"' EXIT

if ! command -v "$NVCC" >/dev/null 2>&1; then
  echo "error: '$NVCC' not found in PATH" >&2
  exit 1
fi

"$NVCC" --version
count=0

compile_one() {
  label="$1"
  file="$2"
  target="$3"
  extra_args="${4:-}"
  for prec in f64 f32 df64; do
    cu="$TMPDIR_CU/${label}_${prec}.cu"
    ptx="$TMPDIR_CU/${label}_${prec}.ptx"
    if [ -n "$target" ]; then
      # shellcheck disable=SC2086
      "$BIN" emit "$file" "$target" --target cuda --precision "$prec" $extra_args -o "$cu"
    else
      # shellcheck disable=SC2086
      "$BIN" emit "$file" --target cuda --precision "$prec" $extra_args -o "$cu"
    fi
    "$NVCC" --ptx -arch="$CUDA_ARCH" -std=c++17 -allow-unsupported-compiler -o "$ptx" "$cu"
    if ! grep -q '\.visible \.entry ' "$ptx"; then
      echo "FAIL: no PTX kernel entry generated for $label ($prec)" >&2
      exit 1
    fi
    count=$((count + 1))
  done
  echo "  [nvcc --ptx PASS] $label (f64, f32, df64)"
}

compile_one ols_w_ols   examples/ols.sel        w_ols
compile_one ols_w_nnls  examples/ols.sel        w_nnls
# every target of the file in one .cu: the preamble once, each target's kernels
# under their own names
compile_one ols_all     examples/ols.sel        ""
compile_one attn        examples/attn.sel       attn
compile_one recurrence  examples/recurrence.sel opt_u
compile_one kmeans      examples/kmeans.sel     centers
compile_one mlp_xor     examples/mlp_xor.sel    fit

if [ -n "${SEL_REPO:-}" ] && [ -d "$SEL_REPO/examples/files" ]; then
  printf '%s' 'abacabadabacabaeabacabadabacabafabacabadabacabaeabacabadabacabagabacabadabacabaeabacabadabacabah' > "$TMPDIR_CU/markov2.txt"
  compile_one sel_catenary        "$SEL_REPO/examples/files/curves/catenary.sel"         ""
  compile_one sel_brachistochrone "$SEL_REPO/examples/files/curves/brachistochrone.sel"  ""
  compile_one sel_transformer     "$SEL_REPO/examples/files/transformer/transformer.sel" "" "--data-dir $TMPDIR_CU"
  compile_one sel_pendulum        "$SEL_REPO/examples/files/pendulum/pendulum.sel"       ""
  compile_one sel_rolls           "$SEL_REPO/examples/files/convection/rolls.sel"        ""
fi

echo "check_cuda_nvcc: PASS ($count .cu -> .ptx compilations verified with $NVCC -arch=$CUDA_ARCH)"
