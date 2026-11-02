#!/bin/bash
# Explicit user-approved desktop path; no scheduler submission or fake job ID.
set -euo pipefail
: "${GRMD_REPO:?immutable checkout required}"
: "${VERIFY_PROJECT:?actual allocation project required}"
: "${VERIFY_COMMIT:?registered execution SHA required}"
: "${A9_OUTPUT:?separate output directory required}"
: "${JOB_ID:?actual parent desktop allocation required}"
: "${NSLOTS:?actual allocation slots required}"
cd "$GRMD_REPO"
export PYTHONPATH="$GRMD_REPO/src" TMPDIR=/tmp
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export CUDA_VISIBLE_DEVICES="" TOKENIZERS_PARALLELISM=false MALLOC_ARENA_MAX=2
# Sixteen-GiB virtual address-space ceiling per process, not a RAM reservation.
ulimit -v 16777216
taskset -c 0,1 .venv/bin/python scripts/e8_cpu_guard.py --cores 2 --module scripts.active.verify_project_relocation -- --desktop --expected-commit "$VERIFY_COMMIT" --output "$A9_OUTPUT/verification/desktop-$JOB_ID"
exec taskset -c 0-3 .venv-t2i/bin/python scripts/e8_cpu_guard.py --cores 4 --module guidance_benchmark.pixart.scorecard -- run --desktop --expected-commit "$VERIFY_COMMIT" --output "$A9_OUTPUT"
