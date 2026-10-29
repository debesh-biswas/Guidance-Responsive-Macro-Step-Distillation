#!/bin/bash -l
#$ -N grmd-a8-detector
#$ -P cs505am
#$ -cwd
#$ -o runs
#$ -j y
#$ -l h_rt=01:00:00
#$ -l gpus=1
#$ -l gpu_memory=48G
#$ -l mem_per_core=8G
#$ -pe omp 2
#$ -q a40,a100,l40s,h200
#$ -m bea
#$ -M dbeeby@bu.edu
#$ -notify
set -euo pipefail
: "${GRMD_REPO:?immutable absolute repository path required}"
: "${HF_HOME:?absolute existing HF cache required}"
cd "$GRMD_REPO"
source .venv-t2i/bin/activate
export PYTHONPATH="$GRMD_REPO/src"
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
exec python scripts/e8_cpu_guard.py --cores 2 --module guidance_benchmark.pixart.reassessment -- run
