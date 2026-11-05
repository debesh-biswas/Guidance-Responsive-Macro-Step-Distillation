#!/bin/bash -l
#$ -N grmd-e18
#$ -cwd
#$ -o runs
#$ -j y
#$ -l h_rt=02:00:00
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
: "${E18_HF_HOME:?explicit job-local relocated cache required}"
: "${E18_COMMIT:?registered execution SHA required}"
: "${E18_REPLICATE:?replicate index 0,1 or 2 required}"
: "${E18_APPROVED:?explicit E18 approval required}"
cd "$GRMD_REPO"
if test -n "${T2I_CUDA_MODULE:-}"; then module load "$T2I_CUDA_MODULE"; fi
export PYTHONPATH="$GRMD_REPO/src" TMPDIR=/tmp
# Login profiles may reset HF caches; restore the job-local cache after startup.
export HF_HOME="$E18_HF_HOME"
export HF_HUB_CACHE="$E18_HF_HOME/hub"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TOKENIZERS_PARALLELISM=false MALLOC_ARENA_MAX=2
exec .venv-t2i/bin/python scripts/e8_cpu_guard.py --cores 4 --module guidance_benchmark.pixart.student_costate.run -- run --replicate "$E18_REPLICATE" --expected-commit "$E18_COMMIT"
