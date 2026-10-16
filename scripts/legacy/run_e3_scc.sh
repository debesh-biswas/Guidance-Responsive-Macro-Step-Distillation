#!/bin/bash -l
#$ -N grmd-e3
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
echo "Closed historical run: git checkout exp/E3-final; use the original scripts/ path there." >&2
exit 2
source .venv/bin/activate
export PYTHONUNBUFFERED=1

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

MPLCONFIGDIR="${TMPDIR:-/tmp}/matplotlib" gr-benchmark calibrate-teacher-guidance \
  --teacher-checkpoint artifacts/e1-teacher.pt \
  --teacher-report reports/e1-teacher-training.json \
  --development-targets data/benchmark/validation_targets.npz \
  --confirmation-targets data/benchmark/e3_confirmation_targets.npz \
  --results-dir results/E3-teacher-guidance-calibration \
  --report reports/e3-teacher-guidance-calibration.json \
  --figure reports/e3-teacher-guidance-calibration.png \
  --summary reports/e3-teacher-guidance-calibration-summary.md \
  --spec experiments/E3-teacher-guidance-calibration/spec.md \
  --strengths 50 100 200 400 800 \
  --intervention-times 0.3 0.5 0.7 \
  --development-count 200 \
  --development-seeds 103 107 109 \
  --confirmation-count 1000 \
  --confirmation-target-seed 7707 \
  --confirmation-seeds 59 61 67 \
  --steps 50 \
  --batch-size 128 \
  --reference-strength 200 \
  --reference-time 0.5 \
  --device cuda
