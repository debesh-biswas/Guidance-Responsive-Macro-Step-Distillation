# E6 completed-run artifacts

- Job `8070857`; successful scheduler exit; negative development calibration.
- Clean executed commit `32ababf05890acbd59405349310fa5f99e4af58f`.
- Report `reports/e6-mnist-teacher-calibration.json`, SHA-256
  `2068c5691f79871b23c41c8524540cbcbaa5403cff4b5f997d177ef01928661a`.
- [Generated summary](summary.md), copied directly from
  `reports/e6-mnist-teacher-calibration-summary.md` produced by committed code.
- Checkpoints/recovery and full histories:
  `results/E6-mnist-teacher-calibration/models/`.
- Raw development outputs, flags/confidences and hash manifests:
  `results/E6-mnist-teacher-calibration/units/`.
- Fixed first-six grids: `results/E6-mnist-teacher-calibration/grids/`.
- Frozen null selection: `results/E6-mnist-teacher-calibration/selection.json`.
- Scheduler log: `runs/grmd-e6.o8070857`.
- Dataset provenance and isolated training-derived partitions: `data/mnist/`.

Both classifiers completed ten epochs; both teachers twenty epochs. All 26
development arms have three noise seeds. No real confirmation archive was
opened and no generated confirmation units exist. Official test files remain
untouched. Runtime artifacts are ignored; all source/input/configuration/model
hashes and hardware/software/timing remain in the full report and unit records.
