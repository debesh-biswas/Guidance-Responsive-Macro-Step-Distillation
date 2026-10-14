#!/bin/bash -l
#$ -N grmd-a5
#$ -cwd
#$ -o runs
#$ -j y
#$ -l h_rt=00:15:00
#$ -l gpus=1
#$ -l gpu_memory=16G
#$ -l mem_per_core=4G
#$ -pe omp 4
#$ -m bea
#$ -M dbeeby@bu.edu

set -euo pipefail
: "${GRMD_REPO:?submit with qsub -v GRMD_REPO=/absolute/path/to/repository}"
cd "$GRMD_REPO"
source .venv/bin/activate
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${NSLOTS:-4}"
export MPLCONFIGDIR="${TMPDIR:-/tmp}/matplotlib"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python -m guidance_benchmark.mnist_audit --device cuda
