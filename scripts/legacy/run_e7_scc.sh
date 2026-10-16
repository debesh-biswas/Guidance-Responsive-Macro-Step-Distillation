#!/bin/bash -l
#$ -N grmd-e7
#$ -cwd
#$ -o runs
#$ -j y
#$ -l h_rt=04:00:00
#$ -l gpus=1
#$ -l gpu_memory=16G
#$ -l mem_per_core=4G
#$ -pe omp 8
#$ -m bea
#$ -M dbeeby@bu.edu

set -euo pipefail
: "${GRMD_REPO:?submit with qsub -v GRMD_REPO=/absolute/path/to/repository}"
cd "$GRMD_REPO"
# Closed protocol: stop before activating an environment or reading runtime inputs.
echo "Closed historical run: git checkout exp/E7-final; use the original scripts/ path there." >&2
exit 2
source .venv/bin/activate
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${NSLOTS:-8}"
export MPLCONFIGDIR="${TMPDIR:-/tmp}/matplotlib"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python -m guidance_benchmark.legacy.mnist.mnist_duration --device cuda
