#!/bin/bash
#SBATCH -J flowmbpo_stage1
#SBATCH -p ice-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=80G
#SBATCH -t 12:00:00
#SBATCH -o logs/%x-%j.out

set -euo pipefail

module load cuda/12.1 || true

CONDA_ROOT=${CONDA_ROOT:-/storage/ice1/2/9/eliu354/miniconda3}
CONDA_ENV_PATH=/storage/ice1/2/9/eliu354/conda_envs/flow-mbpo
CONDA_SH="$CONDA_ROOT/etc/profile.d/conda.sh"

if [[ ! -f "$CONDA_SH" ]]; then
  echo "[ERROR] conda initialization script not found at $CONDA_SH." >&2
  exit 1
fi

# shellcheck disable=SC1090
source "$CONDA_SH"
if ! conda activate "$CONDA_ENV_PATH" >/dev/null 2>&1; then
  echo "[ERROR] failed to activate conda environment '$CONDA_ENV_PATH'." >&2
  exit 1
fi

export PATH="$CONDA_PREFIX/bin:${PATH//:$CONDA_PREFIX\/bin/}"
hash -r

export PYTHON="$CONDA_PREFIX/bin/python"
export MUJOCO_GL=${MUJOCO_GL:-osmesa}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}

if [[ -n "${CONDA_PREFIX:-}" ]]; then
  NV_ROOT="$CONDA_PREFIX/lib/python3.$(python -c 'import sys; print(sys.version_info.minor)')/site-packages/nvidia"
  export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$NV_ROOT/nvjitlink/lib:$NV_ROOT/cublas/lib:$NV_ROOT/cusparse/lib:$NV_ROOT/cudnn/lib:$NV_ROOT/cusolver/lib:$NV_ROOT/cufft/lib:$NV_ROOT/curand/lib:$NV_ROOT/nvtx/lib:${LD_LIBRARY_PATH:-}"
fi

mkdir -p logs

echo "[env] python=$PYTHON"
"$PYTHON" -V

ENVS=(${ENVS:-Hopper-v2 Walker2d-v2})
SEEDS=(${SEEDS:-0 1 2 3 4})

NUM_EPOCH=${NUM_EPOCH:-300}
ROLLOUT_MIN=${ROLLOUT_MIN:-1}
ROLLOUT_MAX=${ROLLOUT_MAX:-1}

BASELINE_LR=${BASELINE_LR:-0.001}
BASELINE_WEIGHT_DECAY=${BASELINE_WEIGHT_DECAY:-1e-5}

CFM_INTEGRATOR_STEPS=${CFM_INTEGRATOR_STEPS:-2}
CFM_MC_SAMPLES=${CFM_MC_SAMPLES:-1}
CFM_MIN_VARIANCE=${CFM_MIN_VARIANCE:-1e-4}

echo "[sbatch] Flow-MBPO Stage-1 comparison starting (envs=${ENVS[*]}, seeds=${SEEDS[*]})"

for ENV_NAME in "${ENVS[@]}"; do
  for SEED in "${SEEDS[@]}"; do
    echo "[sbatch][baseline] env=${ENV_NAME} seed=${SEED}"
    BASELINE_CMD=(
      "$PYTHON" mbpo_pytorch/main_mbpo.py
      --env_name "$ENV_NAME"
      --model_type pytorch
      --rollout_min_length "$ROLLOUT_MIN"
      --rollout_max_length "$ROLLOUT_MAX"
      --model_lr "$BASELINE_LR"
      --model_weight_decay "$BASELINE_WEIGHT_DECAY"
      --num_epoch "$NUM_EPOCH"
      --seed "$SEED"
      --use_decay True
    )
    srun --exclusive -N1 -n1 "${BASELINE_CMD[@]}"

    echo "[sbatch][cfm] env=${ENV_NAME} seed=${SEED}"
    CFM_CMD=(
      "$PYTHON" mbpo_pytorch/main_mbpo.py
      --env_name "$ENV_NAME"
      --model_type cfm
      --rollout_min_length "$ROLLOUT_MIN"
      --rollout_max_length "$ROLLOUT_MAX"
      --cfm_integrator_steps "$CFM_INTEGRATOR_STEPS"
      --cfm_mc_samples "$CFM_MC_SAMPLES"
      --cfm_min_variance "$CFM_MIN_VARIANCE"
      --num_epoch "$NUM_EPOCH"
      --seed "$SEED"
    )
    srun --exclusive -N1 -n1 "${CFM_CMD[@]}"
  done
done

echo "[sbatch] Flow-MBPO Stage-1 comparison completed"
