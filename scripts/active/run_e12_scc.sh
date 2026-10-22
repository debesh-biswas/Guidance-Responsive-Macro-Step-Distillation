#!/bin/bash -l
#$ -N grmd-e12
#$ -cwd
#$ -o runs
#$ -j y
#$ -l h_rt=12:00:00
#$ -l gpus=1
#$ -l gpu_memory=48G
#$ -l mem_per_core=32G
#$ -pe omp 2
#$ -m bea
#$ -M dbeeby@bu.edu
#$ -notify
set -euo pipefail
: "${GRMD_REPO:?immutable absolute repository path required}"
: "${HF_HOME:?absolute existing HF cache required}"
: "${E12_ACTION:?prepare controls or train required}"
cd "$GRMD_REPO"
if test -n "${T2I_CUDA_MODULE:-}"; then module load "$T2I_CUDA_MODULE"; fi
source .venv-t2i/bin/activate
export PYTHONPATH="$GRMD_REPO/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
args=("$E12_ACTION" --root "${E12_RUN_ROOT:-results/E12-pixart-student-baselines}")
if test "$E12_ACTION" = train; then args+=(--arm "${E12_ARM:?arm required}" --seed "${E12_SEED:?seed required}"); fi
if test "${E12_CONTINUATION:-0}" = 1; then args+=(--continuation); fi
exec python scripts/e8_cpu_guard.py --cores 2 --module guidance_benchmark.pixart.student.run -- "${args[@]}"
