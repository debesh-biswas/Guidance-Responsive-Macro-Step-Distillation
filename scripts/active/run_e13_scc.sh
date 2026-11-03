#!/bin/bash -l
#$ -N grmd-e13-pilot
#$ -cwd
#$ -o runs
#$ -j y
#$ -l h_rt=00:59:00
#$ -l gpus=1
#$ -l gpu_memory=48G
#$ -l gpu_type=A40|A100|L40S|H200
#$ -l mem_per_core=8G
#$ -pe omp 8
#$ -m bea
#$ -M dbeeby@bu.edu
#$ -notify
set -euo pipefail
: "${GRMD_REPO:?immutable absolute checkout required}"
: "${E13_HF_HOME:?explicit job-local relocated cache required}"
: "${E13_COMMIT:?registered execution SHA required}"
: "${E13_RUN_ROOT:?approved separate attempt root required}"
: "${E13_PROJECT:?actual project required}"
: "${E13_PILOT_APPROVED:?explicit pilot approval required}"
cd "$GRMD_REPO"
if test -n "${T2I_CUDA_MODULE:-}"; then module load "$T2I_CUDA_MODULE"; fi
export PYTHONPATH="$GRMD_REPO/src" TMPDIR=/tmp
export HF_HOME="$E13_HF_HOME"
export HF_HUB_CACHE="$E13_HF_HOME/hub"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TOKENIZERS_PARALLELISM=false MALLOC_ARENA_MAX=2
exec .venv-t2i/bin/python scripts/e8_cpu_guard.py --cores 4 --module guidance_benchmark.pixart.student_response.run -- --expected-commit "$E13_COMMIT" --root "$E13_RUN_ROOT"
