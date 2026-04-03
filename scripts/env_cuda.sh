#!/usr/bin/env bash
# Source before training so gsplat's JIT CUDA build sees a full toolkit and a
# nvcc-compatible host compiler (conda g++ 15 often fails against older nvcc).
#
#   source scripts/env_cuda.sh
#   python main.py --img-path image.jpg --model-type 2dgs
#
# Adjust CUDA_ROOT if your toolkit lives elsewhere.

CUDA_ROOT="${CUDA_ROOT:-/usr/local/cuda}"

if [[ ! -f "${CUDA_ROOT}/include/cuda_runtime_api.h" ]]; then
  echo "env_cuda.sh: missing ${CUDA_ROOT}/include/cuda_runtime_api.h" >&2
  return 1 2>/dev/null || exit 1
fi

export CUDA_HOME="${CUDA_ROOT}"
export PATH="${CUDA_HOME}/bin:${PATH}"

# Use a nvcc-supported host GCC when conda ships g++ 15+ on PATH.
if [[ -x /usr/bin/g++-12 && -x /usr/bin/gcc-12 ]]; then
  export CC="${CC:-/usr/bin/gcc-12}"
  export CXX="${CXX:-/usr/bin/g++-12}"
fi
# If nvcc still rejects your default g++, try (last resort):
# export NVCC_PREPEND_FLAGS="-allow-unsupported-compiler"
