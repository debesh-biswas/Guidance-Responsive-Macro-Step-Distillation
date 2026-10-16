#!/bin/bash -l
#$ -N grmd-a3
#$ -cwd
#$ -o runs
#$ -j y
#$ -l h_rt=01:00:00
#$ -l gpus=1
#$ -l gpu_memory=16G
#$ -pe omp 4
#$ -m bea
#$ -M dbeeby@bu.edu

set -euo pipefail

: "${GRMD_REPO:?submit with qsub -v GRMD_REPO=/absolute/path/to/repository}"

cd "$GRMD_REPO"
# Closed protocol: stop before activating an environment or reading runtime inputs.
echo "Closed historical run: git checkout analysis/A3-final; use the original scripts/ path there." >&2
exit 2
source .venv/bin/activate
export PYTHONUNBUFFERED=1

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

MPLCONFIGDIR="${TMPDIR:-/tmp}/matplotlib" gr-benchmark analyze-e2-validity \
  --teacher-checkpoint artifacts/e1-teacher.pt \
  --response-checkpoint artifacts/e2-structured-response.pt \
  --training-report reports/e2-structured-training.json \
  --targets data/benchmark/e2_confirmation_targets.npz \
  --reference-report reports/e2-structure-aware-confirmation.json \
  --csv results/A3-e2-validity-analysis/per-sample.csv \
  --report reports/a3-e2-validity.json \
  --figure reports/a3-e2-validity.png \
  --summary reports/a3-e2-validity-summary.md \
  --count 1000 \
  --target-seed 6606 \
  --steps 50 \
  --intervention-time 0.5 \
  --guidance-strength 200 \
  --seeds 43 47 53 \
  --reproduction-tolerance 1e-6 \
  --device cuda
