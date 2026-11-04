#!/bin/bash -l
#$ -N grmd-e16-verify
#$ -cwd
#$ -o runs
#$ -j y
#$ -l h_rt=00:30:00
#$ -l no_gpu=TRUE
#$ -l mem_per_core=8G
#$ -pe omp 2
#$ -m bea
#$ -M dbeeby@bu.edu
#$ -notify
set -euo pipefail
: "${GRMD_REPO:?immutable checkout required}"
: "${E16_COMMIT:?execution commit required}"
: "${E16_VERIFY_OUTPUT:?verification result directory required}"
cd "$GRMD_REPO"
export PYTHONPATH="$GRMD_REPO/src" PYTHONDONTWRITEBYTECODE=1 TMPDIR=/tmp
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS=2 OMP_THREAD_LIMIT=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 MALLOC_ARENA_MAX=2
exec .venv/bin/python scripts/active/e16_verify.py --expected-commit "$E16_COMMIT" --output "$E16_VERIFY_OUTPUT"
