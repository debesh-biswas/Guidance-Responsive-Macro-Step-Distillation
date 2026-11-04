#!/bin/bash -l
#$ -N grmd-e16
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
: "${GRMD_REPO:?immutable absolute checkout required}"
: "${E16_SOURCE_REPO:?existing E14/E12 source repository required}"
: "${E16_HF_HOME:?explicit relocated model cache required}"
: "${E16_COMMIT:?registered source SHA required}"
: "${E16_REPLICATE:?replicate index required}"
: "${E16_PROJECT:?actual SCC project required}"
cd "$GRMD_REPO"
if test -n "${T2I_CUDA_MODULE:-}"; then module load "$T2I_CUDA_MODULE"; fi
export PYTHONPATH="$GRMD_REPO/src" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$E16_HF_HOME" HF_HUB_CACHE="$E16_HF_HOME/hub"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TOKENIZERS_PARALLELISM=false MALLOC_ARENA_MAX=2
export OMP_NUM_THREADS=2 OMP_THREAD_LIMIT=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
exec .venv-t2i/bin/python scripts/e8_cpu_guard.py --cores 2 --module guidance_benchmark.pixart.outcome_response.run -- run --source "$E16_SOURCE_REPO" --replicate "$E16_REPLICATE" --expected-commit "$E16_COMMIT"
