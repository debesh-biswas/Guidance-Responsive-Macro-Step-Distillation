#!/bin/bash -l
#$ -N grmd-e12-report
#$ -cwd
#$ -o runs
#$ -j y
#$ -l h_rt=01:00:00
#$ -l mem_per_core=8G
#$ -pe omp 2
#$ -m bea
#$ -M dbeeby@bu.edu
set -euo pipefail
: "${GRMD_REPO:?immutable absolute repository path required}"
: "${HF_HOME:?absolute existing HF cache required}"
cd "$GRMD_REPO"
source .venv-t2i/bin/activate
export PYTHONPATH="$GRMD_REPO/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
exec python scripts/e8_cpu_guard.py --cores 2 --module guidance_benchmark.pixart.student.run -- aggregate --root "${E12_RUN_ROOT:-results/E12-pixart-student-baselines}"
