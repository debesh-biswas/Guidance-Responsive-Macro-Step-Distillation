#!/bin/bash -l
#$ -N grmd-e12-view
#$ -cwd
#$ -o runs
#$ -j y
#$ -l h_rt=01:00:00
#$ -l mem_per_core=8G
#$ -pe omp 2
#$ -m bea
#$ -M dbeeby@bu.edu
set -euo pipefail
: "${E12_PRESENTATION_REPO:?absolute original presentation repository required}"
cd "$E12_PRESENTATION_REPO"
source .venv-t2i/bin/activate
export PYTHONPATH="$E12_PRESENTATION_REPO/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
exec python scripts/e8_cpu_guard.py --cores 2 --module experiments.E11-pixart-window-response.make_explainer -- --output results/E11-explainer/pixart-explainer.html --count 3
