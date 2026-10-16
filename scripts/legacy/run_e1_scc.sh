#!/bin/bash -l
#$ -N grmd-e1
#$ -cwd
#$ -o runs
#$ -j y
#$ -l h_rt=12:00:00
#$ -l gpus=1
#$ -l gpu_memory=16G
#$ -pe omp 8

set -euo pipefail

: "${GRMD_REPO:?submit with qsub -v GRMD_REPO=/absolute/path/to/repository}"

cd "$GRMD_REPO"
# Closed protocol: stop before activating an environment or reading runtime inputs.
echo "Closed historical run: git checkout exp/E1-final; use the original scripts/ path there." >&2
exit 2
source .venv/bin/activate

gr-benchmark train-teacher \
  --data data/benchmark \
  --checkpoint artifacts/e1-teacher.pt \
  --report reports/e1-teacher-training.json \
  --epochs 20 \
  --batch-size 128 \
  --learning-rate 0.001 \
  --base-channels 32 \
  --seed 17 \
  --device cuda

gr-benchmark train-response \
  --data data/benchmark \
  --teacher-checkpoint artifacts/e1-teacher.pt \
  --checkpoint artifacts/e1-response.pt \
  --report reports/e1-response-training.json \
  --epochs 20 \
  --batch-size 128 \
  --learning-rate 0.001 \
  --base-channels 32 \
  --development-count 200 \
  --steps 50 \
  --intervention-time 0.5 \
  --guidance-strength 200 \
  --train-seed 101 \
  --development-seed 103 \
  --seed 41 \
  --device cuda

MPLCONFIGDIR="${TMPDIR:-/tmp}/matplotlib" gr-benchmark compare-responses \
  --checkpoint artifacts/e1-teacher.pt \
  --response-checkpoint artifacts/e1-response.pt \
  --targets data/benchmark/validation_targets.npz \
  --report reports/e1-oracle-response.json \
  --preview reports/e1-oracle-response.png \
  --calibration-count 200 \
  --target-offset 200 \
  --count 800 \
  --steps 50 \
  --intervention-time 0.5 \
  --guidance-strength 200 \
  --seeds 29 31 37 \
  --device cuda
