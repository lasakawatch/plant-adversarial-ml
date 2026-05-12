#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
ENV_DIR="${PLANTADV_ENV:-/home/naufal/miniforge3/envs/plantadv}"
PYTHON_BIN="$ENV_DIR/bin/python"
NVIDIA_ROOT="$ENV_DIR/lib/python3.11/site-packages/nvidia"
OUTPUT_DIR="${1:-outputs/sinta2_full_mobilenet_wsl_gpu}"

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
export TF_GPU_ALLOCATOR="${TF_GPU_ALLOCATOR:-cuda_malloc_async}"
export TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-1}"

cd "$ROOT_DIR"
mkdir -p "$OUTPUT_DIR"

read -r -a MODEL_ARGS <<< "${MODELS:-MobileNetV2}"
read -r -a ATTACK_ARGS <<< "${ATTACK_METHODS:-FGSM PGD}"

CMD=(
  "$PYTHON_BIN" cloud_experiment/run_full_gpu_experiment.py
  --data-root "${DATA_ROOT:-data/tfds/downloads/extracted}" \
  --output-dir "$OUTPUT_DIR" \
  --models "${MODEL_ARGS[@]}" \
  --batch-size "${BATCH_SIZE:-16}" \
  --head-epochs "${HEAD_EPOCHS:-10}" \
  --fine-tune-epochs "${FINE_TUNE_EPOCHS:-40}" \
  --fine-tune-layers "${FINE_TUNE_LAYERS:-40}" \
  --max-per-class "${MAX_PER_CLASS:-0}" \
  --attack-methods "${ATTACK_ARGS[@]}" \
  --attack-samples "${ATTACK_SAMPLES:-0}" \
  --pgd-steps "${PGD_STEPS:-10}"
)

if [[ "${MIXED_PRECISION:-1}" == "1" ]]; then
  CMD+=(--mixed-precision)
fi

if [[ "${DEFENSE_ONLY:-0}" == "1" ]]; then
  CMD+=(--defense-only)
fi

if [[ "${SKIP_DEFENSE_TRAINING:-0}" == "1" ]]; then
  CMD+=(--skip-defense-training)
fi

if [[ "${RUN_DEFENSE:-1}" == "1" ]]; then
  CMD+=(
    --run-defense
    --defense-model "${DEFENSE_MODEL:-MobileNetV2}"
    --defense-epochs "${DEFENSE_EPOCHS:-20}"
  )
fi

exec "${CMD[@]}"
