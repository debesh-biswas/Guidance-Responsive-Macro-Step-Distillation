#!/bin/bash -l
#$ -N grmd-study1-gligen
#$ -cwd
#$ -o runs
#$ -j y
#$ -l h_rt=04:00:00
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
: "${STUDY1_HF_HOME:?model cache required}"
: "${STUDY1_COMMIT:?registered execution SHA required}"
cd "$GRMD_REPO"
export PYTHONPATH="$GRMD_REPO/src" TMPDIR=/tmp
export HF_HOME="$STUDY1_HF_HOME" HF_HUB_CACHE="$STUDY1_HF_HOME/hub"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false MALLOC_ARENA_MAX=2
exec .venv-t2i/bin/python scripts/e8_cpu_guard.py --cores 4 --module guidance_benchmark.studies.box_conditioned.gligen -- --expected-commit "$STUDY1_COMMIT" --limit "${STUDY1_LIMIT:-0}"
