# E9: fifty more MNIST teacher epochs

Preregistered in [spec.md](spec.md), commit b9d6789, after merged E8.
RF/DDPM continue100→150 from full E8 recovery, preserving optimizer/EMA/RNG.
CapacityUNet remains6,469,889 parameters; no E1–E8 source changes.

- New adapter: src/guidance_benchmark/capacity_extension.py.
- Parent: results/E8-mnist-capacity-teacher/models/{flow,diffusion}-recovery.pt,
  verified against E8's committed result-manifest.json.
- Child: results/E9-mnist-150-epochs/models/{flow,diffusion}-recovery.pt;
  intent manifests explain fingerprint transition; original files untouched.
- Child snapshots100/150, train/dev paired seeds and frozen evaluation/gates.
- Reports: reports/e9-mnist-150-epochs.json/.md, including paired changes.
- Development grids reuse the frozen engine and inherited E8 sample ID prefix;
  run/report/root and explicit parent lineage identify E9. No confirmation flag
  exists: the runner always stops before real confirmation, even on a dev pass.
- Hash/spec/source/input/software mismatch aborts instead of resetting training.
  Exact CPU continuation verified synthetically; cross-GPU numerical identity is
  not guaranteed. CUDA RNG visible-device count must match saved state.

Run checks sequentially, never overlapping test/smoke numerical processes:

```bash
MPLCONFIGDIR=/tmp/grmd-e9-check .venv/bin/python scripts/e8_cpu_guard.py --cores 2 --tests
```

Parent-only hash/state audit (no archive/model calls):

```bash
.venv/bin/python scripts/e8_cpu_guard.py --cores 2 --module experiments.E9-mnist-150-epochs.parent_preflight
```

The extension tests include a tiny synthetic end-to-end parent/child smoke,
interrupted child resume, immutable parent checks and cached replay. No real
MNIST archive or frozen classifier is used by this smoke. See verification.json.

Submission (explicitly authorized by user):

```bash
qsub -P cs505am -v GRMD_REPO=/projectnb/cs505am/students/dbeeby/Guidance-Responsive-Macro-Step-Distillation scripts/run_e9_scc.sh
```

One GPU>=16GB, eight cores,32GB, twelve-hour walltime; begin/end/abort email to
user's configured address. All numerical pools/affinity capped at8, inter-op1.
Estimated2–4h after scheduling on a comparable V100; extra guidance can increase
this. Saved-output timing calculation in compute-estimate.json/estimate.py.
No continuous monitoring. JOB_LOG.md records scheduler ID and actuals.

Restart by resubmitting the same command against unchanged clean source/spec/
config/input files. Completed import/training/evaluation units are reused; at most
an unfinished epoch or unit repeats. No automatic scheduler relaunch. Keep this
branch active while the job runs. No real confirmation/test data is authorized.

## Completed outcome

Job8131672 completed successfully; both teachers reached150. RF passes the unguided teacher gate, but no guidance setting passes all frozen gates. DDPM remains below the unguided quality floor. See [generated results](summary.md) and [artifact hashes](result-manifest.json). No confirmation or response training occurred. Actual GPU and scheduler timing are in JOB_LOG.md. No follow-on run authorized.
