#!/bin/bash -l
#$ -N grmd-e2
#$ -cwd
#$ -o runs
#$ -j y
#$ -l h_rt=12:00:00
#$ -l gpus=1
#$ -l gpu_memory=16G
#$ -pe omp 8
#$ -m bea
#$ -M dbeeby@bu.edu

set -euo pipefail

: "${GRMD_REPO:?submit with qsub -v GRMD_REPO=/absolute/path/to/repository}"

cd "$GRMD_REPO"
# Closed protocol: stop before activating an environment or reading runtime inputs.
echo "Closed historical run: git checkout exp/E2-final; use the original scripts/ path there." >&2
exit 2
source .venv/bin/activate
export PYTHONUNBUFFERED=1

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

gr-benchmark generate-e2-confirmation \
  --output data/benchmark/e2_confirmation_targets.npz \
  --count 1000 \
  --seed 6606

gr-benchmark train-structured-response \
  --data data/benchmark \
  --teacher-checkpoint artifacts/e1-teacher.pt \
  --teacher-report reports/e1-teacher-training.json \
  --checkpoint artifacts/e2-structured-response.pt \
  --recovery-checkpoint artifacts/e2-structured-recovery.pt \
  --report reports/e2-structured-training.json \
  --loss-weights 0.0 0.01 0.03 0.1 \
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

if .venv/bin/python -c 'import json, sys; sys.exit(0 if json.load(open("reports/e2-structured-training.json"))["selected"] else 1)'
then
  MPLCONFIGDIR="${TMPDIR:-/tmp}/matplotlib" gr-benchmark confirm-e2 \
    --teacher-checkpoint artifacts/e1-teacher.pt \
    --e1-checkpoint artifacts/e1-response.pt \
    --e1-report reports/e1-response-training.json \
    --structured-checkpoint artifacts/e2-structured-response.pt \
    --training-report reports/e2-structured-training.json \
    --targets data/benchmark/e2_confirmation_targets.npz \
    --report reports/e2-structure-aware-confirmation.json \
    --preview reports/e2-structure-aware-confirmation.png \
    --count 1000 \
    --target-seed 6606 \
    --steps 50 \
    --intervention-time 0.5 \
    --guidance-strength 200 \
    --seeds 43 47 53 \
    --device cuda
else
  echo "E2 failed development eligibility; confirmation archive was not loaded"
fi
