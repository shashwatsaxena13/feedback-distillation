#!/bin/bash
#SBATCH --job-name=grpo-fod-qwen3-4b
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=512G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/slurm-%j.out
# --- cluster-specific knobs: uncomment/edit for your scheduler ---
##SBATCH --partition=<your-partition>
##SBATCH --constraint=<your-gpu-constraint>   # e.g. a 48GB-VRAM constraint
##SBATCH --exclude=<bad-nodes>

# GRPO + Method 1 (multi-query FOD) training of Qwen3-4B-Instruct-2507.
#
# Submit with (override any of the env vars below on the command line):
#   sbatch scripts/slurm/grpo_fod_qwen3_4b.slurm
#
# Method: docs/method.md (Case 1). Config: configs/grpo_fod_qwen3_4b.yaml.

set -euo pipefail

# ---- paths: override these for your environment ----------------------------
export PROJECT_ROOT=${PROJECT_ROOT:-$(pwd)}
# Where to write checkpoints / LoRA adapters (keep large outputs off small quotas).
OUTPUT_ROOT=${OUTPUT_ROOT:-${PROJECT_ROOT}/outputs}
# A parquet dataset dir containing train.parquet + test.parquet with a `prompt`
# column (+ whatever your reward function needs as ground truth).
export DATA_DIR=${DATA_DIR:?set DATA_DIR to a dir with train.parquet + test.parquet}

export OUTPUT_DIR=${OUTPUT_ROOT}/qwen3_4b_grpo_fod
export EXP_NAME=${EXP_NAME:-qwen3_4b_grpo_fod}

mkdir -p "${OUTPUT_DIR}" "${PROJECT_ROOT}/logs"

echo "=== launch ==="
echo "job_id=${SLURM_JOB_ID:-na}  node=${SLURMD_NODENAME:-na}  gpus=${CUDA_VISIBLE_DEVICES:-?}"
echo "data_dir=${DATA_DIR}"
echo "output_dir=${OUTPUT_DIR}"
echo "exp_name=${EXP_NAME}"
command -v nvidia-smi >/dev/null && nvidia-smi -L || true

# ---- environment: point these at your venv / HF cache ----------------------
# source <path-to-your-venv>/bin/activate
# export PATH="<path-to-your-venv>/bin:${PATH}"   # SLURM may not propagate PATH
# export HF_HOME=<path-to-your-hf-cache>
export HF_HUB_CACHE=${HF_HOME:-$HOME/.cache/huggingface}/hub
export HF_DATASETS_CACHE=${HF_HOME:-$HOME/.cache/huggingface}/datasets
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export VLLM_LOGGING_LEVEL=WARNING
# export WANDB_ENTITY=<your-wandb-entity>   # or unset to log to your default
# src.fod.main imports `src.fod.*`; make sure the project root is on PYTHONPATH
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"

cd "${PROJECT_ROOT}"

# ----- train -----
python -m src.fod.main \
    --config-path="${PROJECT_ROOT}/configs" \
    --config-name=grpo_fod_qwen3_4b \
    ${EXTRA_OVERRIDES:-}

# ----- extract LoRA adapter from the final FSDP checkpoint -----
echo "=== extracting LoRA adapter from final FSDP checkpoint ==="
FINAL_STEP_DIR=$(find "${OUTPUT_DIR}" -maxdepth 1 -type d -name 'global_step_*' 2>/dev/null | sort -V | tail -1)
if [ -z "${FINAL_STEP_DIR}" ]; then
    echo "WARN: no global_step_* dir found under ${OUTPUT_DIR}; nothing to extract"
    exit 0
fi
echo "final FSDP checkpoint: ${FINAL_STEP_DIR}"
if python -m verl.model_merger merge \
        --backend fsdp \
        --local_dir "${FINAL_STEP_DIR}/actor" \
        --target_dir "${OUTPUT_DIR}/final"; then
    echo "LoRA adapter written to ${OUTPUT_DIR}/final — pruning FSDP state"
    find "${OUTPUT_DIR}" -name "model_world_size_*.pt" -delete
    find "${OUTPUT_DIR}" -name "optim_world_size_*.pt" -delete
    find "${OUTPUT_DIR}" -name "extra_state_world_size_*.pt" -delete
    echo "=== final disk usage ==="
    du -sh "${OUTPUT_DIR}"/*
else
    echo "ERROR: model_merger merge failed. FSDP state left in place at ${FINAL_STEP_DIR} for manual retry."
    exit 1
fi
