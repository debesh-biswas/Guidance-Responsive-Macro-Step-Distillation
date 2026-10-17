#!/bin/bash
set -euo pipefail
repo_root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$repo_root"
gad_commit=f49dfd7f33eec1cbe107fa3e4929ca323632471c
if ! test -d third_party/GAD; then
  git clone --no-checkout https://github.com/Hannah1102/GAD.git third_party/GAD
  git -C third_party/GAD checkout --detach "$gad_commit"
fi
test "$(git -C third_party/GAD rev-parse HEAD)" = "$gad_commit"
test -z "$(git -C third_party/GAD status --porcelain --untracked-files=no)"
