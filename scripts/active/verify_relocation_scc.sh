#!/bin/bash -l
#$ -N grmd-reloc-check
#$ -cwd
#$ -o runs
#$ -j y
#$ -l h_rt=01:00:00
#$ -l mem_per_core=8G
#$ -pe omp 2
#$ -m bea
#$ -M dbeeby@bu.edu
#$ -notify
set -euo pipefail
: "${GRMD_REPO:?immutable absolute checkout required}"
: "${VERIFY_PROJECT:?explicit SCC allocation required}"
: "${VERIFY_COMMIT:?registered execution commit required}"
: "${VERIFY_OUTPUT:?absolute per-job output root required}"
: "${HF_HOME:?restored absolute cache path required}"
cd "$GRMD_REPO"
source .venv/bin/activate
export PYTHONPATH="$GRMD_REPO/src"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export CUDA_VISIBLE_DEVICES="" TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OMP_THREAD_LIMIT=1 BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MALLOC_ARENA_MAX=2
exec python scripts/e8_cpu_guard.py --cores 1 --module scripts.active.verify_project_relocation -- --expected-commit "$VERIFY_COMMIT" --output "$VERIFY_OUTPUT/$JOB_ID"
