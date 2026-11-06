#!/bin/bash -l
#$ -N grmd-study1-flux
#$ -cwd
#$ -o runs
#$ -j y
#$ -l h_rt=06:00:00
#$ -l gpus=1
#$ -l gpu_memory=80G
#$ -l gpu_type=A100|H200
#$ -l mem_per_core=12G
#$ -pe omp 8
#$ -m bea
#$ -M dbeeby@bu.edu
#$ -notify
set -euo pipefail
: "${GRMD_REPO:?immutable absolute checkout required}"
: "${STUDY1_HF_HOME:?model cache required}"
: "${STUDY1_COMMIT:?registered execution SHA required}"
: "${STUDY1_ROWS:?number of study rows (0 = all 813)}"
cd "$GRMD_REPO"
test "$(git rev-parse HEAD)" = "$STUDY1_COMMIT" && test -z "$(git status --porcelain --untracked-files=no)"
export PYTHONPATH="$GRMD_REPO/src" TMPDIR=/tmp
export HF_HOME="$STUDY1_HF_HOME" HF_HUB_CACHE="$STUDY1_HF_HOME/hub"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false MALLOC_ARENA_MAX=2
OUT="results/STUDY1-box-conditioned-distilled-pairs/flux${STUDY1_SUFFIX:-}"
ROWS="$OUT/rows.jsonl"
WEIGHTS="$(ls -d "$STUDY1_HF_HOME"/hub/models--FireRedTeam--InstanceAssemble/snapshots/ef39f02e53560348078222c3183bde35ed9772d4/flux)"
mkdir -p "$OUT"
echo "{\"job_id\": \"$JOB_ID\", \"commit\": \"$STUDY1_COMMIT\", \"host\": \"$(hostname)\", \"start\": \"$(date -u +%FT%TZ)\"}" > "$OUT/run-$JOB_ID.start.json"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader > "$OUT/run-$JOB_ID.gpu.txt"
.venv-t2i/bin/python scripts/e8_cpu_guard.py --cores 4 --module guidance_benchmark.studies.box_conditioned.score -- rows --output "$ROWS" --limit "$STUDY1_ROWS"
.venv-ia/bin/python -m guidance_benchmark.studies.box_conditioned.flux_generate --rows "$ROWS" --out "$OUT" --instanceassemble third_party/InstanceAssemble --weights "$WEIGHTS"
.venv-t2i/bin/python scripts/e8_cpu_guard.py --cores 4 --module guidance_benchmark.studies.box_conditioned.score -- score --root "$OUT" --rows "$ROWS"
echo "{\"end\": \"$(date -u +%FT%TZ)\"}" > "$OUT/run-$JOB_ID.end.json"
