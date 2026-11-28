# Artifact cleanup, 2026-11-18 (user-requested)

The user asked to remove every old artifact the project no longer uses, while keeping the results and a way to recreate them. Everything below was **git-ignored runtime output**. Nothing tracked by git was deleted.

## What is kept

- **Committed results:** every unit's spec, config, approval and final report in `experiments/<unit>/`, the reports in `studies/`, and the full history in `UPDATES.md` and `JOB_LOG.md`.
- **Runtime data still read by current code:**
  - `results/E12-pixart-student-baselines`: the frozen students (`training/*/*/checkpoint-slot-1.pt`, `latest.json`) and the preparation metadata.
  - `results/E14-student-response-training`: rows, teacher stores and pairs. Every `run.py` job reads these.
  - `results/E19-layout-aware-response-adapter`: replicate `run.json` and `resolved.json` are read by every `run.py` job.
  - `results/E22-fresh-prompts-and-student-optimization`: fresh-row teacher stores and M1 reports, needed by E30.
  - `results/E28-first-push-network`: the trained networks, which E31 re-evaluates and E29 would use, plus the evaluation stores.
  - `results/M3-first-push-training-data/shard-*`: the training data, which E31 reuses as its first 4,096 prompts.
- **Model cache:** `hf_cache` (teacher, detector, CLIP).

## What was deleted

| Path | Size |
|---|---|
| `results/E3-teacher-guidance-calibration` | 247M |
| `results/E4-teacher-control-headroom` | 402M |
| `results/E5-window-response` | 297M |
| `results/E6-mnist-teacher-calibration` | 170M |
| `results/E7-mnist-longer-training` | 45M |
| `results/E8-mnist-capacity-teacher` | 415M |
| `results/E9-mnist-150-epochs` | 395M |
| `results/A1-e1-validity-analysis` | 2.5M |
| `results/A3-e2-validity-analysis` | 3.1M |
| `results/A5-mnist-quality-proxy-audit` | 29K |
| `results/A8-e11-placement-reassessment` | 459M |
| `results/A9-pixart-placement-quality-scorecard` | 4.0M |
| `results/A10-e14-row-comparison` | 4.6M |
| `results/A11-e14-response-diagnosis` | 1.1M |
| `results/A12-kid-layout-check` | 8.5M |
| `results/A13-kid-uncertainty` | 8.5K |
| `results/E10-pixart-layout-headroom` | 2.8G |
| `results/E10-stub-smoke` | 1.2M |
| `results/E10-stub-smoke-final` | 1.2M |
| `results/E10-release-stub` | 1.2M |
| `results/E10-verification` | 4.0K |
| `results/E10-closure` | 41K |
| `results/E10-assets.json` | 32K |
| `results/E10-assets-offline.json` | 32K |
| `results/E10-evaluators-cpu.json` | 512 |
| `results/E11-pixart-window-response` | 294M |
| `results/E11-pixart-window-response-policy-fix` | 867M |
| `results/E11-verification` | 461K |
| `results/E11-policy-repair-verification` | 462K |
| `results/E11-explainer` | 40M |
| `results/E11-explainer-verification` | 1.0K |
| `results/E12-verification` | 459K |
| `results/E12-report-repair` | 177K |
| `results/E13-student-response-pilot` | 19M |
| `results/E15-response-mechanism-diagnostic` | 37M |
| `results/E16-outcome-trained-residual` | 994M |
| `results/E17-student-response-geometry` | 5.0M |
| `results/E18-learned-costate-push` | 753M |
| `results/E20-gad-trained-response-adapter` | 2.9G |
| `results/E21-teacher-free-response-inputs` | 3.0G |
| `results/E23-quality-wall-and-repair-oracle` | 1.1G |
| `results/E24-first-interval-response-oracles` | 847M |
| `results/E25-scene-anchored-response-oracles` | 1.6G |
| `results/E26-masked-b-learnability-checks` | 634M |
| `results/E27-stronger-masked-target-headroom` | 730M |
| `results/STUDY1-box-conditioned-distilled-pairs` | 242M |
| `results/M2-pixart-gad-setup` | 154K |
| `results/M2-pixart-gad-setup-a40-fix` | 171K |
| `results/M2-pixart-gad-setup-tracker-fix` | 13M |
| `results/CHORE1-project-relocation` | 11M |
| `results/presentation` | 144M |
| `results/E19-layout-aware-response-adapter/replicate-1-failed-8438993` | 553M |
| `results/E19-layout-aware-response-adapter/extension-0-failed-8439556` | 117M |
| `results/E19-layout-aware-response-adapter/extension-1-failed-8440547` | 42K |
| `results/E28-first-push-network/replicate-0-failed-8754788` | 106M |
| `results/E28-first-push-network/replicate-1-cancelled-8754789` | 66K |
| `results/M3-first-push-training-data/pilot` | 106M |
| `results/E12-pixart-student-baselines/conditioning.sqlite` | 116G |
| `results/E12-pixart-student-baselines/student-images` | 169M |
| `results/E12-pixart-student-baselines/demo` | 7.9M |

Old execution worktrees under `.worktrees/` were also removed (`git worktree remove`). They are code snapshots of commits that remain in git history.

## How to recreate any deleted item

1. Find the unit in `JOB_LOG.md`. It lists the job IDs, the exact commit and the job script for every run.
2. Check out that commit, read `experiments/<unit>/spec.md` and `approval.json`, and resubmit the listed `scripts/active/run_*_scc.sh` with the same environment variables (see the matching `UPDATES.md` entry).
3. The runs are deterministic: L40S pinned, fixed seeds and noise rules, FP16 determinism checks. A rerun regenerates the same images and reports up to the logged nondeterminism notes.
4. **Special cases:**
   - `E12…/conditioning.sqlite` is the T5 cache for retraining the students. Rebuild it with the E12 `prepare` step (`src/guidance_benchmark/pixart/student/prepare.py`). It is only needed if the students are retrained, which the project rules out.
   - **M3 pilot:** superseded by the shards (its nudges were fp16). Rerun with `push --part m3-pilot` if needed.
   - **STUDY1:** rerun with `src/guidance_benchmark/studies/box_conditioned/*` and the STUDY1 spec in `studies/`. That needs the deleted FLUX, GLIGEN and InstanceAssemble caches to be re-downloaded first.
