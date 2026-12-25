#!/usr/bin/env bash
set -Eeuo pipefail

# Formal innovation-1 evaluation: frozen J1 parameters, five folds.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$DEFAULT_PROJECT_ROOT}"
CONDA_ENV="${CONDA_ENV:-syt_py38}"
PYTHON_BIN="${PYTHON_BIN:-python}"
RUNTIME_CONFIG="${RUNTIME_CONFIG:-configs/runtime/parallel_innovation1_final_cv.json}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1

cd "$PROJECT_ROOT"

activate_conda_environment() {
  if [[ "${SKIP_CONDA_ACTIVATE:-0}" == "1" ]]; then
    echo "[Environment] Keeping the currently active Python environment."
    return
  fi

  if [[ -n "${CONDA_SH:-}" ]]; then
    if [[ ! -f "$CONDA_SH" ]]; then
      echo "Conda initialization script not found: $CONDA_SH" >&2
      exit 1
    fi
    # shellcheck disable=SC1090
    source "$CONDA_SH"
  elif command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
  elif [[ -f "/opt/anaconda3/etc/profile.d/conda.sh" ]]; then
    # shellcheck disable=SC1091
    source "/opt/anaconda3/etc/profile.d/conda.sh"
  elif [[ "${CONDA_DEFAULT_ENV:-}" == "$CONDA_ENV" ]]; then
    echo "[Environment] Conda environment is already active: $CONDA_ENV"
    return
  else
    echo "Unable to initialize Conda." >&2
    echo "Set CONDA_SH=/path/to/conda.sh, or activate $CONDA_ENV first and set SKIP_CONDA_ACTIVATE=1." >&2
    exit 1
  fi

  conda activate "$CONDA_ENV"
}

activate_conda_environment

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Python executable not found after environment activation: $PYTHON_BIN" >&2
  exit 1
fi

if [[ ! -f "$RUNTIME_CONFIG" ]]; then
  echo "Runtime configuration not found: $RUNTIME_CONFIG" >&2
  exit 1
fi

REQUIRED_DATA_FILES=(
  "data/feta_2.4_preprocessed/manifests/mri_list.txt"
  "data/feta_2.4_preprocessed/manifests/mask_list.txt"
  "data/feta_2.4_preprocessed/manifests/gestational_age.txt"
)
for required_path in "${REQUIRED_DATA_FILES[@]}"; do
  if [[ ! -f "$required_path" ]]; then
    echo "Required FeTA manifest not found: $required_path" >&2
    exit 1
  fi
done


mkdir -p outputs/reproduction outputs/parallel/innovation1_final_cv

"$PYTHON_BIN" -c "import torch; print('[Environment] CUDA available:', torch.cuda.is_available(), '| devices:', torch.cuda.device_count())"
"$PYTHON_BIN" -m experiments.parallel_runner --config "$RUNTIME_CONFIG"

echo "Formal innovation-1 5-fold experiments completed."
echo "Results: $PROJECT_ROOT/outputs/reproduction"
