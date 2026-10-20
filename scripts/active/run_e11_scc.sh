#!/bin/bash -l
#$ -N grmd-e11
#$ -cwd
#$ -o runs
#$ -j y
#$ -l h_rt=12:00:00
#$ -l gpus=1
#$ -l gpu_memory=48G
#$ -l mem_per_core=8G
#$ -pe omp 8
#$ -m bea
#$ -M dbeeby@bu.edu
set -euo pipefail
: "${GRMD_REPO:?absolute repository path required}"
: "${HF_HOME:?user-chosen absolute SCC cache path required}"
cd "$GRMD_REPO"
if test -n "${T2I_CUDA_MODULE:-}"; then module load "$T2I_CUDA_MODULE"; fi
source .venv-t2i/bin/activate
export PYTHONPATH="$GRMD_REPO/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${NSLOTS:-8}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
# Development only. Confirmation is a separately gated command, never an automatic next stage.
python scripts/e8_cpu_guard.py --cores "${NSLOTS:-8}" --module guidance_benchmark.pixart.response.run -- run --root "${E11_RUN_ROOT:-results/E11-pixart-window-response-policy-fix}"
