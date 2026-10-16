#!/bin/bash -l
#$ -N grmd-a1
#$ -cwd
#$ -o runs
#$ -j y
#$ -l h_rt=01:00:00
#$ -l gpus=1
#$ -l gpu_memory=16G
#$ -pe omp 4

set -euo pipefail

: "${GRMD_REPO:?submit with qsub -v GRMD_REPO=/absolute/path/to/repository}"

cd "$GRMD_REPO"
# Closed protocol: stop before activating an environment or reading runtime inputs.
echo "Closed historical run: git checkout analysis/A1-final; use the original scripts/ path there." >&2
exit 2
source .venv/bin/activate

MPLCONFIGDIR="${TMPDIR:-/tmp}/matplotlib" gr-benchmark analyze-e1-validity \
  --teacher-checkpoint artifacts/e1-teacher.pt \
  --response-checkpoint artifacts/e1-response.pt \
  --targets data/benchmark/validation_targets.npz \
  --reference-report reports/e1-oracle-response.json \
  --csv results/A1-e1-validity-analysis/per-sample.csv \
  --report reports/a1-e1-validity.json \
  --figure reports/a1-e1-validity.png \
  --summary reports/a1-e1-validity-summary.md \
  --target-offset 200 \
  --count 800 \
  --steps 50 \
  --intervention-time 0.5 \
  --guidance-strength 200 \
  --seeds 29 31 37 \
  --device cuda
