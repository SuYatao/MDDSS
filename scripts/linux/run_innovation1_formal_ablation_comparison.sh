#!/usr/bin/env bash
set -Eeuo pipefail

# One-command formal 5-fold ablation and comparison for innovation 1.
# Existing complete-method folds are reused and will not be trained again.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$DEFAULT_PROJECT_ROOT}"
CONDA_ENV="${CONDA_ENV:-syt_py38}"
PYTHON_BIN="${PYTHON_BIN:-python}"
RUNTIME_CONFIG="${RUNTIME_CONFIG:-configs/runtime/parallel_innovation1_formal_ablation_comparison.json}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1

cd "$PROJECT_ROOT"

activate_conda_environment() {
  if [[ "${SKIP_CONDA_ACTIVATE:-0}" == "1" ]]; then
    echo "[Environment] Keeping the currently active Python environment."
    return
  fi

  if [[ -n "${CONDA_SH:-}" ]]; then
    [[ -f "$CONDA_SH" ]] || { echo "Conda initialization script not found: $CONDA_SH" >&2; exit 1; }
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
    echo "Unable to initialize Conda. Set CONDA_SH, or activate the environment and set SKIP_CONDA_ACTIVATE=1." >&2
    exit 1
  fi
  conda activate "$CONDA_ENV"
}

activate_conda_environment

[[ -f "$RUNTIME_CONFIG" ]] || { echo "Runtime configuration not found: $RUNTIME_CONFIG" >&2; exit 1; }
for required_path in \
  data/feta_2.4_preprocessed/manifests/mri_list.txt \
  data/feta_2.4_preprocessed/manifests/mask_list.txt \
  data/feta_2.4_preprocessed/manifests/gestational_age.txt; do
  [[ -f "$required_path" ]] || { echo "Required FeTA manifest not found: $required_path" >&2; exit 1; }
done

for fold in 1 2 3 4 5; do
  checkpoint="outputs/reproduction/innovation1_final_5fold/i1_final_5fold_fold${fold}_seed42/pretraining/checkpoints/best.pth"
  [[ -f "$checkpoint" ]] || { echo "Existing full-method checkpoint not found: $checkpoint" >&2; exit 1; }
done

mkdir -p outputs/reproduction outputs/parallel/innovation1_formal_ablation_comparison
"$PYTHON_BIN" -c "import torch; print('[Environment] CUDA available:', torch.cuda.is_available(), '| devices:', torch.cuda.device_count())"
"$PYTHON_BIN" -m experiments.parallel_runner --config "$RUNTIME_CONFIG"

echo "Innovation-1 formal 5-fold ablation and comparison completed."
echo "Results: $PROJECT_ROOT/outputs/reproduction"
