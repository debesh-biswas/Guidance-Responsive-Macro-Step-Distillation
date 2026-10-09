#!/bin/bash -l
#$ -N grmd-e5
#$ -cwd
#$ -o runs
#$ -j y
#$ -l h_rt=12:00:00
#$ -l gpus=1
#$ -l gpu_memory=16G
#$ -l mem_per_core=4G
#$ -pe omp 8
#$ -m bea
#$ -M dbeeby@bu.edu

set -euo pipefail
: "${GRMD_REPO:?submit with qsub -v GRMD_REPO=/absolute/path/to/repository}"
cd "$GRMD_REPO"
source .venv/bin/activate
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/matplotlib"
export OMP_NUM_THREADS="${NSLOTS:-8}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python -m guidance_benchmark.window_response --device cuda --data data/benchmark
