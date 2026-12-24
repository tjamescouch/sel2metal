#!/bin/sh
# THESIS.md T3: closed Metal & CUDA emitters, zero Python/JAX/MPSGraph dependencies.
set -eu

# 1. Only src/msl_codegen.cpp may emit Metal Shading Language `kernel void` definitions.
MSL_EMITTERS=$(grep -rn "kernel void " src/ tools/ tests/ | cut -d: -f1 | sort -u || true)
if [ "$MSL_EMITTERS" != "src/msl_codegen.cpp" ]; then
  echo "FAIL (T3): expected src/msl_codegen.cpp as the sole MSL kernel emitter, got:" >&2
  echo "$MSL_EMITTERS" >&2
  exit 1
fi

# 2. Only src/cuda_codegen.cpp may emit CUDA `__global__ void` definitions.
CUDA_EMITTERS=$(grep -rn "__global__ void " src/ tools/ tests/ | cut -d: -f1 | sort -u || true)
if [ "$CUDA_EMITTERS" != "src/cuda_codegen.cpp" ]; then
  echo "FAIL (T3): expected src/cuda_codegen.cpp as the sole CUDA kernel emitter, got:" >&2
  echo "$CUDA_EMITTERS" >&2
  exit 1
fi

# 2b. Only src/wgsl_codegen.cpp may emit WGSL compute entry points.
WGSL_EMITTERS=$(grep -rn "@compute @workgroup_size" src/ tools/ tests/ | cut -d: -f1 | sort -u || true)
if [ "$WGSL_EMITTERS" != "src/wgsl_codegen.cpp" ]; then
  echo "FAIL (T3): expected src/wgsl_codegen.cpp as the sole WGSL kernel emitter, got:" >&2
  echo "$WGSL_EMITTERS" >&2
  exit 1
fi

# 3. Zero Python, JAX, or MPSGraph hooks anywhere in src/ or tools/.
FORBIDDEN=$(grep -rn -E "Python\.h|pybind11|MPSGraph|popen\(|system\(.*python" src/ tools/ || true)
if [ -n "$FORBIDDEN" ]; then
  echo "FAIL (T3): forbidden Python/MPSGraph dependency found in src/ or tools/:" >&2
  echo "$FORBIDDEN" >&2
  exit 1
fi

# 4. Zero Python scripts anywhere in the repository.
PY_FILES=$(find . -path ./.git -prune -o -name '*.py' -print)
if [ -n "$PY_FILES" ]; then
  echo "FAIL (T3): Python scripts are forbidden in sel2metal:" >&2
  echo "$PY_FILES" >&2
  exit 1
fi

echo "check-closed: PASS (sole emitters: src/msl_codegen.cpp, src/cuda_codegen.cpp, src/wgsl_codegen.cpp; zero Python/JAX/MPSGraph dependencies)"
