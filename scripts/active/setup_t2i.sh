#!/bin/bash
set -euo pipefail
repo_root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$repo_root"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 RAYON_NUM_THREADS=2
: "${HF_HOME:?Set HF_HOME to your SCC cache directory}"
: "${T2I_PYTHON:=python3.12}"
"$T2I_PYTHON" -m venv .venv-t2i
export PIP_CACHE_DIR="$repo_root/.venv-t2i/pip-cache"
.venv-t2i/bin/python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
.venv-t2i/bin/python -m pip install -r configs/pixart/requirements-t2i.txt
.venv-t2i/bin/python -m pip check
mkdir -p runs
.venv-t2i/bin/python -m pip freeze > runs/m2-environment-freeze.txt
# Do not pip-install the legacy project: its NumPy>=2 requirement is separate.
