#!/bin/bash -l
#$ -N grmd-e14
#$ -cwd
#$ -o runs
#$ -j y
#$ -l h_rt=01:30:00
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
: "${E14_HF_HOME:?explicit job-local relocated cache required}"
: "${E14_COMMIT:?registered execution SHA required}"
: "${E14_REPLICATE:?replicate index 0,1 or 2 required}"
: "${E14_PROJECT:?actual project required}"
: "${E14_APPROVED:?explicit E14 approval required}"
cd "$GRMD_REPO"
if test -n "${T2I_CUDA_MODULE:-}"; then module load "$T2I_CUDA_MODULE"; fi
export PYTHONPATH="$GRMD_REPO/src" TMPDIR=/tmp
# Login profiles may reset HF caches; restore the job-local cache after startup.
export HF_HOME="$E14_HF_HOME"
export HF_HUB_CACHE="$E14_HF_HOME/hub"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TOKENIZERS_PARALLELISM=false MALLOC_ARENA_MAX=2
exec .venv-t2i/bin/python scripts/e8_cpu_guard.py --cores 4 --module guidance_benchmark.pixart.student_response.formal_run -- run --replicate "$E14_REPLICATE" --expected-commit "$E14_COMMIT"
