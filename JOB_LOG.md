# SCC Job Log

Record every formal SCC job here. Add the submission details when the job is
queued and fill in the end time, actual runtime, execution host, GPU model, exit
status, and report paths after it leaves the scheduler.

## Job 7908798 — A1 E1 validity-failure analysis

- **Description:** Replay the fixed E1 validation evaluation and diagnose paired scalar-valid/learned-invalid outputs without retraining.
- **Branch / implementation commit:** `A1-e1-validity-analysis` / `7b989d835ce1b19ee69ca2d85ff8af31adb40cbe`.
- **SCC project:** `cs505am`.
- **Submitted:** 2026-10-06 19:00:55 EDT, initially held for job-log registration.
- **Started:** 2026-10-06 19:04:46 EDT.
- **Ended:** 2026-10-06 19:05:16 EDT.
- **Status:** Completed successfully (`failed=0`, `exit_status=0`).
- **Requested resources:** 1 GPU with at least 16 GB GPU memory, 4 CPU cores, and a 1-hour wall-time limit.
- **Execution host:** `scc-203.scc.bu.edu`.
- **GPU model:** NVIDIA Tesla V100-SXM2-16GB.
- **Actual runtime:** 30 seconds from scheduler start to end; the analysis command ran for 14 seconds.
- **Estimated duration at submission:** About 5--15 minutes after scheduling; the actual run completed faster. The enforced upper bound was 1 hour.
- **Combined scheduler output:** `runs/grmd-a1.o7908798`.
- **Generated outputs:** `results/A1-e1-validity-analysis/per-sample.csv`, `reports/a1-e1-validity.json`, `reports/a1-e1-validity.png`, and `reports/a1-e1-validity-summary.md`.
- **Result:** The replay matched every registered E1 aggregate within `4.66e-10`. Among 367 scalar-valid/learned-invalid pairs, 326 (88.83%) failed the disk-IoU threshold, making low disk IoU the sole dominant mechanism. The registered interpretation rule recommends a structure-aware response objective.

## Job 7899825 — E1 oracle-state response

- **Description:** Recreated the registered teacher, trained the oracle-state response model, and evaluated E1 on the fixed validation partition and seeds.
- **Branch / commit:** `E1-oracle-response` / `3a1e4e0689c679ab9adbb117561b4c3075d53fee`
- **SCC project:** `cs505am`
- **Submitted:** 2026-10-06 12:32:01 EDT
- **Started:** 2026-10-06 12:32:41 EDT
- **Ended:** 2026-10-06 14:10:52 EDT
- **Status:** Completed successfully (`failed=0`, `exit_status=0`).
- **Requested resources:** 1 GPU with at least 16 GB GPU memory, 8 CPU cores, and a 12-hour wall-time limit.
- **Execution host:** `scc-204.scc.bu.edu`
- **GPU model:** NVIDIA Tesla V100-SXM2-16GB.
- **Actual runtime:** 1:38:11 (5,891 seconds), from scheduler start to end.
- **Combined scheduler output:** `runs/grmd-e1.o7899825`.
- **Generated reports:** `reports/e1-teacher-training.json`, `reports/e1-response-training.json`, `reports/e1-oracle-response.json`, and `reports/e1-oracle-response.png`.
- **Result:** The learned response beat the scalar baseline on response MSE (`0.005005 < 0.015315`) and constraint satisfaction (`0.03292 > 0.02250`) but failed the validity criterion (`0.72958` versus `0.84833`; maximum permitted deficit `0.02`). E1 therefore failed its registered gate.
- **Provenance note:** The teacher-training report records `git_dirty=true` because Grid Engine created its untracked scheduler-output file in the repository root before that report captured provenance. The response-training and evaluation reports record clean commit `3a1e4e0`; no tracked source file differed from that commit.
