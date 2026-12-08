#!/bin/bash -l
#$ -N grmd-push
#$ -cwd
#$ -o runs
#$ -j y
#$ -l h_rt=03:00:00
#$ -l gpus=1
#$ -l gpu_memory=48G
#$ -l gpu_type=L40S
#$ -l mem_per_core=8G
#$ -pe omp 8
#$ -m bea
#$ -M dbeeby@bu.edu
#$ -notify
set -euo pipefail
: "${GRMD_REPO:?immutable absolute checkout required}"
: "${E19_HF_HOME:?explicit job-local relocated cache required}"
: "${E19_COMMIT:?registered execution SHA required}"
: "${PUSH_MODE:?generate or train required}"
cd "$GRMD_REPO"
if test -n "${T2I_CUDA_MODULE:-}"; then module load "$T2I_CUDA_MODULE"; fi
export PYTHONPATH="$GRMD_REPO/src" TMPDIR=/tmp
# Login profiles may reset HF caches; restore the job-local cache after startup.
export HF_HOME="$E19_HF_HOME"
export HF_HUB_CACHE="$E19_HF_HOME/hub"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TOKENIZERS_PARALLELISM=false MALLOC_ARENA_MAX=2
case "$PUSH_MODE" in
  generate)
    : "${PUSH_PART:?m3-pilot | m3-shard-K | e28 | e29-data-shard-K | e29 | e30 | e31-data-shard-K | e31}"
    : "${E19_REPLICATE:?replicate index required}"
    : "${E19_APPROVED:?explicit approval required}"
    exec .venv-t2i/bin/python scripts/e8_cpu_guard.py --cores 4 --module guidance_benchmark.pixart.response_unet.run -- push --part "$PUSH_PART" --replicate "$E19_REPLICATE" --expected-commit "$E19_COMMIT" ;;
  train)
    : "${PUSH_STAGE:?first or second}"
    : "${PUSH_RUNS:?name:fraction:seed:variant list}"
    exec .venv-t2i/bin/python scripts/e8_cpu_guard.py --cores 4 --module guidance_benchmark.pixart.response_unet.pushnet -- --stage "$PUSH_STAGE" --runs "$PUSH_RUNS" --expected-commit "$E19_COMMIT" ${PUSH_UNIT:+--unit "$PUSH_UNIT"} ${PUSH_WINDOW:+--window "$PUSH_WINDOW"} ;;
  *) echo "bad PUSH_MODE" >&2; exit 2 ;;
esac
