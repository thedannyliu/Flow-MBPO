#!/bin/bash
#SBATCH -J flowmbpo_stage1
#SBATCH -p ice-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=80G
#SBATCH -t 12:00:00
#SBATCH -o logs/%x-%j.out

set -euo pipefail

module load cuda/12.1 || true

# Bypass conda; use the env directly
ENV_PATH=${ENV_PATH:-/storage/ice1/2/9/eliu354/conda_envs/flow-mbpo}
if [[ ! -x "$ENV_PATH/bin/python" ]]; then
  echo "[ERROR] missing python at $ENV_PATH/bin/python" >&2
  exit 1
fi

export PATH="$ENV_PATH/bin:${PATH//:$ENV_PATH\/bin/}"
hash -r

export PYTHON="$ENV_PATH/bin/python"
# Prefer EGL on GPU nodes to avoid OSMesa + PyOpenGL issues
export MUJOCO_GL=${MUJOCO_GL:-egl}
export MUJOCO_EGL_DEVICE_ID=${MUJOCO_EGL_DEVICE_ID:-0}
# Ensure PyOpenGL (if imported) also uses EGL
export PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}
# Ignore user site-packages (~/.local) to prevent version leakage
export PYTHONNOUSERSITE=1
# Reduce TensorFlow verbosity when imported transitively
export TF_CPP_MIN_LOG_LEVEL=${TF_CPP_MIN_LOG_LEVEL:-2}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}

NV_ROOT="$ENV_PATH/lib/python3.$($PYTHON -c 'import sys; print(sys.version_info.minor)')/site-packages/nvidia"
export LD_LIBRARY_PATH="$ENV_PATH/lib:$NV_ROOT/nvjitlink/lib:$NV_ROOT/cublas/lib:$NV_ROOT/cusparse/lib:$NV_ROOT/cudnn/lib:$NV_ROOT/cusolver/lib:$NV_ROOT/cufft/lib:$NV_ROOT/curand/lib:$NV_ROOT/nvtx/lib:${LD_LIBRARY_PATH:-}"

mkdir -p logs

echo "[env] python=$PYTHON"
"$PYTHON" -V

ENVS=(${ENVS:-Hopper-v4 Walker2d-v4})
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
