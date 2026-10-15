# E8 completed run and implementation handoff

Job `8118391` completed both teachers and the full unguided development grid,
but failed the registered quality floor. See [generated results](summary.md)
and [artifact hashes](result-manifest.json). Actual runtime was 3h13m49s on one
Tesla V100-SXM2-16GB, with eight-core affinity and inter-op one. No restart
was needed. Neither guidance nor real confirmation was triggered. A6 is merged;
E8 stays on `E8-mnist-capacity-teacher` for review. No further run is authorized.
Official test sets and real confirmation remain untouched.

The new `CapacityUNet` has 6,469,889 trainable parameters with the requested
base 64, multipliers (1,2,2), two encoder ResBlocks/level and lowest-resolution
attention. The standard decoder consumes three skips/level; see the registered
spec for exact architecture. This matches a 5–10 million interpretation of
“510M”, not 510 million. No model-size inflation was introduced.

New code is independent of existing E1–E7 paths:

- `capacity_unet.py`: configurable residual/attention model.
- `capacity_training.py`: AdamW, linear warmup, gradient clipping, EMA and
  exact per-epoch atomic recovery with fingerprint and snapshot integrity.
- `capacity_experiment.py`: frozen input/model verification, independent
  Euler/DDIM samplers, dev-only deterministic selection, cached raw units,
  immutable selection and explicit confirmation approval.
- `capacity_smoke.py`: synthetic CPU-only end-to-end fixture and conditional
  compute planning. Uses no real data or weights.
- `cpu_budget.py` and `scripts/e8_cpu_guard.py`: enforce the user CPU budget
  before numerical-library imports; checks run sequentially on two CPUs.
- `tests/test_capacity_teacher.py`: shapes/count/determinism, sampler equations,
  zero-guidance, exact resume/mismatch rejection, selection/cache/approval gates,
  and SHA-256 invariance of all pre-E8 source/config/script/experiment/test paths.

## Local verification (tiny synthetic inputs only)

```bash
MPLCONFIGDIR=/tmp/grmd-e8-smoke .venv/bin/python scripts/e8_cpu_guard.py --cores 2 --module guidance_benchmark.capacity_smoke
MPLCONFIGDIR=/tmp/grmd-e8-tests .venv/bin/python scripts/e8_cpu_guard.py --cores 2 --tests
```

`smoke.json`/`smoke.md` record measured tiny CPU throughput and conditional GPU
planning assumptions. They are not scientific results or a GPU benchmark.
The real batch-128 memory footprint and GPU runtime remain unverified.
Run these commands sequentially. The guard pins every Linux thread to at most
two CPUs, limits OpenMP/BLAS/NumExpr/PyTorch pools and uses one PyTorch inter-op
thread. SCC uses the same guard with at most eight scheduler-allocated CPUs.

## Submit only after explicit user approval

From the repository on SCC, using the committed E8 branch and existing
Python/CUDA environment:

```bash
qsub -P cs505am -v GRMD_REPO=/projectnb/cs505am/students/dbeeby/Guidance-Responsive-Macro-Step-Distillation scripts/run_e8_scc.sh
```

The script requests one >=16GB GPU, eight cores, 32GB host memory and a twelve-hour
ceiling; atomic epoch recovery permits a separately approved resubmission if
needed. Email begin/end/abort is configured. Record the returned job ID in
JOB_LOG/UPDATES before releasing a held submission. Never run heavy work on a
login node. User authorized submission on 2026-10-15; job ID/status is recorded
in JOB_LOG.md. The twelve-hour ceiling supersedes the original four-hour
planning cap; the earlier smoke report retains its historical resource note.

Default execution stops at `awaiting_confirmation_approval` after any dev pass.
The standalone CLI exposes `--allow-confirmation` for a later explicitly
approved invocation; the SCC script intentionally supplies no such flag.
It cannot bypass development failure or mutate its frozen selection.
