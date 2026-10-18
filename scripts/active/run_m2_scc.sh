#!/bin/bash -l
#$ -N grmd-m2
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
# CUDA module is user-selected/TBD; CUDA wheels otherwise use the node driver.
if test -n "${T2I_CUDA_MODULE:-}"; then module load "$T2I_CUDA_MODULE"; fi
source .venv-t2i/bin/activate
export PYTHONPATH="$GRMD_REPO/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS="${NSLOTS:-8}"
export MPLCONFIGDIR="${TMPDIR:-/tmp}/m2-mpl"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TOKENIZERS_PARALLELISM=false
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python scripts/e8_cpu_guard.py --cores "${NSLOTS:-8}" --module guidance_benchmark.pixart.smoke -- run --root "${M2_RUN_ROOT:-results/M2-pixart-gad-setup}"
