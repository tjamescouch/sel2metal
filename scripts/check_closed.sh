#!/bin/sh
# THESIS.md T3: single closed Metal emitter, zero Python/JAX dependencies in src/.
set -eu

# 1. Only src/msl_codegen.cpp may emit Metal Shading Language `kernel void` definitions.
EMITTERS=$(grep -rn "kernel void " src/ | cut -d: -f1 | sort -u || true)
if [ "$EMITTERS" != "src/msl_codegen.cpp" ]; then
  echo "FAIL (T3): expected src/msl_codegen.cpp as the sole MSL kernel emitter, got:" >&2
  echo "$EMITTERS" >&2
  exit 1
fi

# 2. Zero Python, JAX, or MPSGraph hooks anywhere in src/.
FORBIDDEN=$(grep -rn -E "Python\.h|pybind11|MPSGraph|popen\(|system\(.*python" src/ || true)
if [ -n "$FORBIDDEN" ]; then
  echo "FAIL (T3): forbidden Python/MPSGraph dependency found in src/:" >&2
  echo "$FORBIDDEN" >&2
  exit 1
fi

echo "check-closed: PASS (sole emitter: src/msl_codegen.cpp; zero Python/JAX/MPSGraph dependencies)"
