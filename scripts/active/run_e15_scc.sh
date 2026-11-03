#!/bin/bash -l
#$ -N grmd-e15-diag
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
: "${GRMD_REPO:?immutable absolute code checkout required}"
: "${E15_SOURCE_REPO:?absolute existing E14 source repository required}"
: "${E15_OUTPUT:?absolute separate diagnostic output required}"
: "${E15_COMMIT:?registered execution commit required}"
: "${E15_PROJECT:?actual SCC project required}"
cd "$GRMD_REPO"
export PYTHONPATH="$GRMD_REPO/src" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false MALLOC_ARENA_MAX=2
export OMP_NUM_THREADS=2 OMP_THREAD_LIMIT=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
.venv/bin/python -c 'import json;from pathlib import Path;b=json.loads(Path("experiments/E15-response-mechanism-diagnostic/budget.json").read_text());assert b["expected_wallclock_seconds"]<=1800 and b["gpu_hours"]==0 and b["worker_cores"]==2'
exec .venv/bin/python scripts/e8_cpu_guard.py --cores 2 --module guidance_benchmark.pixart.response_diagnostic_run -- run --source "$E15_SOURCE_REPO" --output "$E15_OUTPUT" --expected-commit "$E15_COMMIT"
