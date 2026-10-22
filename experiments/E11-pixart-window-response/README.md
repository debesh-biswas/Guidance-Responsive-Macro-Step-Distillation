# E11: fixed-window oracle-response feasibility

**Closed-negative on development:** repaired job8213632 completed on L40S with
software exit0, but failed the registered response gate. See generated
[summary.md](summary.md) and [summary.json](summary.json) for all seeds/gates.
Confirmation was not opened. No E11 rerun or approximate-state transfer is
justified by this result. The commands and repair notes below are historical
reproduction instructions, not a request to resubmit.

Fresh TDM/GAD student and prompt-control baselines are independently authorized
by [decision0003](../../docs/decisions/0003-independent-student-baselines.md);
they do not relabel E11 or permit an ours-equipped student.

Registered spec commit: `044464d`. Repair scope: [policy-repair.md](policy-repair.md) (`e3e95e3`). Read [spec.md](spec.md) and
[decision0002](../../docs/decisions/0002-pixart-window-response.md).
E10 is closed as `full_guidance_only`, not single-intervention success.

This stage learns the cumulative latent endpoint response of the frozen
five-nudge policy674→449. It receives x674 and only the first applied delta.
The compact FP32 response model has115,236 parameters. It uses true teacher
states and ordinary teacher continuation; this experiment cannot establish a
few-step speedup. No full teacher/student distillation is included.

## Data and execution

Annotation-only preparation is complete in `data/e11-pixart-prompts/`.
[prompt-manifest.json](prompt-manifest.json) freezes source/output hashes and
all512 excluded original M2/E10 image IDs. New512/64/128 ordered train/dev/
confirmation prompts are disjoint. Confirmation metadata was prepared from
annotations, but never opened by development or used in training. No original
confirmation prompt file, generated-image archive or official test data was read in this unit.
Original job8196734 sampled1536 training pairs, then failed its independent-gradient comparison before response training. This repair has not run on CUDA; see policy-repair.md and JOB_LOG.md. The old run and caches remain intact.

With the branch checked out and clean, submit **development only** from SCC:

```bash
qsub -P cs505am -v GRMD_REPO=/projectnb/cs505am/students/dbeeby/Guidance-Responsive-Macro-Step-Distillation,HF_HOME=/projectnb/cs505am/students/dbeeby/hf_cache,E11_RUN_ROOT=results/E11-pixart-window-response-policy-fix scripts/active/run_e11_scc.sh
```

A new full retry needs approval under AGENTS.md's long-run budget rule; the current fix request does not submit it. The previous explicit submission authorization applied to job8196734. Record the
returned job ID and scheduler submit time in JOB_LOG.md; no new retry job ID exists yet (failed job8196734 is preserved).
The script requests one>=48GB-class GPU,8cores,64GB host RAM,12hours, with
begin/end/abort email to dbeeby@bu.edu. Desktop verification uses only2cores.

[budget.json](budget.json) is generated from saved E10 L40S timing, with a
conservative two-full-trajectory bound/pair,1.5GPU-hour unmeasured training
allowance and factor2 margin. Plan about6hours after start, excluding queue;
check after the begin email and around6hours. Other-card speed is unmeasured.
The actual run may finish sooner. Confirmation has a separate estimate and is
not part of the submitted job. CPU smoke timings are not GPU estimates.

## Restart and outputs

Resubmit the same command/root after a walltime interruption, from unchanged
execution sources/spec/config/data/assets. `E11_RUN_ROOT` can specify a fresh root
but must not bypass a mismatch. Pair caching is atomic per paired trajectory;
training checkpoints every epoch/seed include optimizer/RNG/history; rendering
and scoring are atomic per image. Each completed unit is hash-validated. Maximum
scientific replay: one unfinished pair, epoch or image. Do not delete old files
or silently adapt batch size, policy, precision, seeds or limits on OOM.

Repaired default root: `results/E11-pixart-window-response-policy-fix/`:
The original root is preserved. Do not bypass source mismatch rejection or copy old pair caches into the repaired run. Changed sampler implementation requires fresh generation.

Before bulk generation, `images/sampler-validation.json` records passing checks for both first train/dev rows and their registered seeds. A failed preflight stops before any bulk pairs or response training.


- `run.json`: every attempt's commit, versions, node/GPU/resources, timestamps,
  final status/errors; scheduler accounting supplies actual allocation runtime.
- `artifacts/pairs/`: x674, applied delta674, unguided x449, true response and
  JSON-encoded pair diagnostics in NPZ; no future quantity enters model inputs.
- `artifacts/training/`: all per-epoch/seed model+optimizer/RNG checkpoints,
  histories, SHA commit pointers and config/source/input fingerprint.
- `images/units/`: six arms including independent reference; PNG, final latent,
  score/features and integrity commits. Pair metadata logs collection work;
  `response_seconds` and `continuation_decode_seconds` are component timings,
  **not complete inference latency**. No matched-cost claim is made here.
- `images/candidate.json`: three model hashes at the one shared MSE-selected
  epoch, frozen before image evaluation. No alternative-epoch fallback.
- `images/development.json`, `report.json/.md`: every method/seed, mean/sample
  std, CSR/gain, response MSE, CLIP/KID, failures and decision.
- `images/selection.json`: exists only if development passes all gates, including
  fresh oracle headroom. A separate approved confirmation command must validate
  this SHA before data/model access. It never starts automatically.

A dev failure stops at its report. A confirmed pass permits planning an
approximate-state experiment; only that stage's success would justify few-step
integration and matched-latency comparisons against GAD/extra-evaluation/FMRG.
No implementation or claim is invented for those contingent stages.

## Reproduction and verification

No dependencies added. Teacher/evaluator pins and licences are inherited from
[E10 sources](../E10-pixart-layout-headroom/sources.md). Raw annotation source
hashes match M2. Earlier experiment execution sources remain byte-identical.

Offline commands (run sequentially):

```bash
PYTHONPATH=src .venv/bin/python scripts/e8_cpu_guard.py --cores 2 --tests
PYTHONPATH=src .venv-t2i/bin/python scripts/e8_cpu_guard.py --cores 2 --module guidance_benchmark.pixart.response.run -- smoke --root results/E11-policy-repair-verification/stub
```

The synthetic smoke uses an8-channel,one-block network on8x8 arrays for2epochs;
the default115,236-parameter architecture has separate shape/count/determinism
coverage. The synthetic smoke intentionally fails its response gate and verifies that
confirmation remains blocked; that is a successful software check, not scientific
negative evidence. See verification-policy-repair.json for the repair test/log/source hashes. Original verification.json is preserved as historical evidence.
Actual pretrained CUDA fit, throughput, equivalence and interrupted GPU resume
are not yet verified. Runtime uses the frozen E10 loop and retains the original tolerances. It checks unguided/upstream equivalence and saved-response continuation against the same realized guided trajectory, without recomputing the five gradients.

A failure of this fixed compact architecture would not prove that all window-response models are infeasible. Retain its saved outputs and diagnose before any separately registered repair.
