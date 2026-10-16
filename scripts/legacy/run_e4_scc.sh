#!/bin/bash -l
#$ -N grmd-e4
#$ -cwd
#$ -o runs
#$ -j y
#$ -l h_rt=01:00:00
#$ -l gpus=1
#$ -l gpu_memory=16G
#$ -l mem_per_core=8G
#$ -pe omp 4
#$ -m bea
#$ -M dbeeby@bu.edu

set -euo pipefail

: "${GRMD_REPO:?submit with qsub -v GRMD_REPO=/absolute/path/to/repository}"

cd "$GRMD_REPO"
# Closed protocol: stop before activating an environment or reading runtime inputs.
echo "Closed historical run: git checkout exp/E4-final; use the original scripts/ path there." >&2
exit 2
source .venv/bin/activate
export PYTHONUNBUFFERED=1

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

MPLCONFIGDIR="${TMPDIR:-/tmp}/matplotlib" gr-benchmark run-e4-headroom \
  --teacher-checkpoint artifacts/e1-teacher.pt \
  --teacher-report reports/e1-teacher-training.json \
  --development-targets data/benchmark/validation_targets.npz \
  --confirmation-targets data/benchmark/e4_confirmation_targets.npz \
  --results-dir results/E4-teacher-control-headroom \
  --report reports/e4-teacher-control-headroom.json \
  --figure reports/e4-teacher-control-headroom.png \
  --summary reports/e4-teacher-control-headroom-summary.md \
  --spec experiments/E4-teacher-control-headroom/spec.md \
  --windows single short long all \
  --total-strengths 100 200 400 800 1600 \
  --slide-times 0.1 0.2 0.3 0.5 \
  --slide-fractions 0.5 0.75 1.0 \
  --development-count 200 \
  --development-seeds 103 107 109 \
  --confirmation-count 1000 \
  --confirmation-target-seed 8808 \
  --confirmation-seeds 71 73 79 \
  --steps 50 \
  --batch-size 128 \
  --reference-strength 100 \
  --device cuda
