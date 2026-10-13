# E5 completed-run artifacts

- Scheduler job: `7999572`; `failed=0`, `exit_status=0`.
- Clean executed commit: `8afa3940f27ff8991b037ca1c0a4d2f0a1a20492`.
- Repository root: `/projectnb/cs505am/students/dbeeby/Guidance-Responsive-Macro-Step-Distillation`.
- Report: `reports/e5-window-response.json`.
  SHA-256: `46007151568b764196da99c050b21b278bdee00c357fa9d1dc8216c510916fa4`.
- Selected model: `artifacts/e5-window-response.pt`.
  SHA-256: `d05dd0fcfa47195f07beeae775e65bdb87c60425aee36019dab0c2420664b375`.
- Recovery checkpoint: `artifacts/e5-window-recovery.pt`.
- Training histories, pair caches, frozen selection and raw confirmation
  outputs/per-sample evaluator records: `results/E5-window-response/`.
- Fresh confirmation targets: `data/benchmark/e5_confirmation_targets.npz`.
- Scheduler log: `runs/grmd-e5.o7999572`.
- Figure: `reports/e5-window-response.png`.
- [Generated summary](summary.md): copied from the completed run's
  `reports/e5-window-response-summary.md`, produced by committed
  `window_response.render_summary` directly from its report. Includes all five
  methods with population standard deviations over noise seeds 83/89/97.

All four registered objective weights have complete 20-epoch histories.
The training cache contains 10,000 pairs; development contains 200 pairs.
Source/spec/input/configuration hashes, software, hardware and timestamps
remain in the report and cache manifests. Runtime artifacts stay outside git.
