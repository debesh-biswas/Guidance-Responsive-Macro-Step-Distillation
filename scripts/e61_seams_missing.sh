# E61 follow-up: seams for rows whose region was not saved (run from a frozen worktree; one core on the desktop).
set -e
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
taskset -c 4 .venv/bin/python scripts/e61_seam_regions.py
mkdir -p results/E60-shifted-window-students/summary results/E50-run-b-push-only/summary
for W in B C D E; do
  taskset -c 4 .venv/bin/python -m guidance_benchmark.pixart.seams --store results/E60-shifted-window-students/$W --regions regions60.npz \
    --only win${W}_runa_push_p075_nolate win${W}_runa_push_p075 --out results/E60-shifted-window-students/summary/seams-$W.json
done
taskset -c 4 .venv/bin/python -m guidance_benchmark.pixart.seams --store results/E50-run-b-push-only --regions regions50.npz \
  --only combo_full_n0_e030_p075 --out results/E50-run-b-push-only/summary/seams.json
