#!/bin/bash -l
#$ -N grmd-e22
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
: "${E19_REPLICATE:?replicate index 0,1 or 2 required}"
: "${E19_APPROVED:?explicit approval required}"
: "${E22_COMMAND:?e22-tune or e22 required}"
case "$E22_COMMAND" in e22-tune|e22) ;; *) echo "bad E22_COMMAND" >&2; exit 2;; esac
cd "$GRMD_REPO"
if test -n "${T2I_CUDA_MODULE:-}"; then module load "$T2I_CUDA_MODULE"; fi
export PYTHONPATH="$GRMD_REPO/src" TMPDIR=/tmp
# Login profiles may reset HF caches; restore the job-local cache after startup.
export HF_HOME="$E19_HF_HOME"
export HF_HUB_CACHE="$E19_HF_HOME/hub"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TOKENIZERS_PARALLELISM=false MALLOC_ARENA_MAX=2
exec .venv-t2i/bin/python scripts/e8_cpu_guard.py --cores 4 --module guidance_benchmark.pixart.response_unet.run -- "$E22_COMMAND" --replicate "$E19_REPLICATE" --expected-commit "$E19_COMMIT"
