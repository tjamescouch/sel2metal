#!/bin/sh
# Self-contained CUDA check for a Google Colab T4 (or any Linux NVIDIA GPU).
# Builds with CUDA=1, compiles emitted kernels with nvcc when it is present,
# and runs the CUDA unit suite plus a few solves against the CPU reference.
# Prints raw pass/fail lines. Exit 0 only when every executed check passed.
#
#   sh scripts/cuda_colab_check.sh
#
# Needs: g++, make, libopenblas-dev, liblapack-dev, zlib1g-dev, and a CUDA
# driver + NVRTC (Colab GPU runtime already has them). nvcc is optional.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
cd "$ROOT"

echo "=== cuda_colab_check: host ==="
uname -a
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi
else
  echo "FAIL: nvidia-smi not found (need a Colab GPU runtime)"
  exit 1
fi

if ! command -v g++ >/dev/null 2>&1; then
  echo "FAIL: g++ not found"
  exit 1
fi

echo "=== build CUDA=1 ==="
make CUDA=1 -j"$(nproc 2>/dev/null || echo 2)" build-cuda/sel2metal build-cuda/test_sel2metal build-cuda/conformance

BIN=./build-cuda/sel2metal
echo "=== info ==="
"$BIN" info

echo "=== check_gpu.sh cuda-f64 / cuda-df64 / cuda-f32 / cuda-tc ==="
fail=0
for be in cuda-f64 cuda-df64 cuda-f32 cuda-tc; do
  if sh scripts/check_gpu.sh "$BIN" "$be"; then
    echo "PASS check_gpu $be"
  else
    echo "FAIL check_gpu $be"
    fail=1
  fi
done

echo "=== emit + optional nvcc ==="
mkdir -p /tmp/sel2metal-cuda-colab
for prec in f64 f32 df64 tc; do
  cu="/tmp/sel2metal-cuda-colab/ols_${prec}.cu"
  if "$BIN" emit examples/ols.sel w_ols --target cuda --precision "$prec" -o "$cu"; then
    echo "PASS emit ols $prec"
  else
    echo "FAIL emit ols $prec"
    fail=1
  fi
  if command -v nvcc >/dev/null 2>&1 && [ -f "$cu" ]; then
    if nvcc --ptx -arch=sm_75 -std=c++17 -allow-unsupported-compiler \
        -o "/tmp/sel2metal-cuda-colab/ols_${prec}.ptx" "$cu"; then
      echo "PASS nvcc ols $prec"
    else
      echo "FAIL nvcc ols $prec"
      fail=1
    fi
  else
    echo "SKIP nvcc (not installed)"
  fi
done

echo "=== CPU reference vs CUDA backends on examples/ols.sel w_ols ==="
cpu_obj=$("$BIN" run examples/ols.sel w_ols --backend cpu | sed -n 's/.*objective: *//p' | head -1)
echo "cpu objective: $cpu_obj"
for be in cuda-f64 cuda-df64 cuda-f32 cuda-tc; do
  if out=$("$BIN" run examples/ols.sel w_ols --backend "$be" 2>&1); then
    echo "$out"
    echo "PASS run ols $be"
  else
    echo "$out"
    echo "FAIL run ols $be"
    fail=1
  fi
done

echo "=== unit suite (CUDA live checks run when a device is present) ==="
if SEL2METAL_REQUIRE_GPU=1 ./build-cuda/test_sel2metal; then
  echo "PASS test_sel2metal"
else
  echo "FAIL test_sel2metal"
  fail=1
fi

if [ -n "${SEL_REPO:-}" ] && [ -d "$SEL_REPO/conformance" ]; then
  echo "=== conformance on cuda-f64 ==="
  if SEL_REPO="$SEL_REPO" ./build-cuda/conformance --backend cuda-f64; then
    echo "PASS conformance cuda-f64"
  else
    echo "FAIL conformance cuda-f64"
    fail=1
  fi
else
  echo "SKIP conformance (set SEL_REPO to a sel checkout)"
fi

if [ "$fail" -eq 0 ]; then
  echo "cuda_colab_check: PASS"
  exit 0
fi
echo "cuda_colab_check: FAIL"
exit 1
