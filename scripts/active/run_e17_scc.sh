#!/bin/bash -l
#$ -N grmd-e17
#$ -cwd
#$ -o runs
#$ -j y
#$ -l h_rt=00:45:00
#$ -l gpus=1
#$ -l gpu_memory=48G
#$ -l gpu_type=L40S
#$ -l mem_per_core=8G
#$ -pe omp 8
#$ -m bea
#$ -M dbeeby@bu.edu
#$ -notify
set -euo pipefail
: "${GRMD_REPO:?immutable checkout required}"
: "${E17_SOURCE_REPO:?existing source repository required}"
: "${E17_HF_HOME:?relocated model cache required}"
: "${E17_COMMIT:?execution commit required}"
: "${E17_PROJECT:?actual project required}"
cd "$GRMD_REPO"
if test -n "${T2I_CUDA_MODULE:-}"; then module load "$T2I_CUDA_MODULE"; fi
export PYTHONPATH="$GRMD_REPO/src" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$E17_HF_HOME" HF_HUB_CACHE="$E17_HF_HOME/hub"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TOKENIZERS_PARALLELISM=false MALLOC_ARENA_MAX=2
export OMP_NUM_THREADS=2 OMP_THREAD_LIMIT=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
exec .venv-t2i/bin/python scripts/e8_cpu_guard.py --cores 2 --module guidance_benchmark.pixart.response_geometry_run -- run --source "$E17_SOURCE_REPO" --expected-commit "$E17_COMMIT"
