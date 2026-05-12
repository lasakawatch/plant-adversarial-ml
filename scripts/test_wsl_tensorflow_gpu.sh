#!/usr/bin/env bash
set -euo pipefail

ENV_DIR="${PLANTADV_ENV:-/home/naufal/miniforge3/envs/plantadv}"
PYTHON_BIN="$ENV_DIR/bin/python"
NVIDIA_ROOT="$ENV_DIR/lib/python3.11/site-packages/nvidia"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python environment not found: $PYTHON_BIN" >&2
  exit 1
fi

if [[ -d "$NVIDIA_ROOT" ]]; then
  CUDA_LIB_PATHS=""
  for libdir in "$NVIDIA_ROOT"/*/lib; do
    [[ -d "$libdir" ]] || continue
    CUDA_LIB_PATHS="${CUDA_LIB_PATHS:+$CUDA_LIB_PATHS:}$libdir"
  done
  export LD_LIBRARY_PATH="${CUDA_LIB_PATHS:+$CUDA_LIB_PATHS:}${LD_LIBRARY_PATH:-}"
  export PATH="$NVIDIA_ROOT/cuda_nvcc/bin:$PATH"
  export XLA_FLAGS="--xla_gpu_cuda_data_dir=$NVIDIA_ROOT/cuda_nvcc"
fi

export TF_FORCE_GPU_ALLOW_GROWTH=true

"$PYTHON_BIN" - <<'PY'
import tensorflow as tf

gpus = tf.config.list_physical_devices("GPU")
print("TensorFlow:", tf.__version__)
print("GPU devices:", gpus)
if not gpus:
    raise SystemExit("TensorFlow has not registered a GPU yet.")
PY
