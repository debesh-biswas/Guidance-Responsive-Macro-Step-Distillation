# Guidance-Responsive Macro-Step Distillation

## Paper (final)

**[Learning to Push: Carrying Training-Free Layout Guidance into Few-Step Diffusion Students](Learning_to_Push.pdf)** — Debesh Biswas, Boston University. ICCV 2027 format; main paper, references and appendix in one PDF.

Training-free layout guidance places an object inside a user-given box by repeatedly nudging the noisy latent, which needs many sampling steps. Few-step distilled students leave almost none, and guiding them directly (student self-guidance) moves objects but redraws most of the scene. The paper learns what the guidance would have done: a small network, trained offline on a 20-step PixArt-α teacher, predicts how the teacher's guidance over a window of its steps changes the latent, and a 4-step student applies this learned push once at a guidance point, together with a few of its own nudges and the background copied back from the unguided student. On COCO the method places more objects in their box than student self-guidance for early and middle guidance windows, matches it for the latest ones while keeping most of the scene, and for the earliest window surpasses the guided teacher at about half its sampling time.

- Paper source, generated tables and figure scripts: [`paper/iccv2027/`](paper/iccv2027/) (`scripts/make_tables.py` writes every table and the number macros from logged runs).
- Experiment records: `experiments/` (one specification per unit), run log [`UPDATES.md`](UPDATES.md), cluster jobs [`JOB_LOG.md`](JOB_LOG.md).

## Project history

The project started from a broader question: preserve the endpoint response to guidance inside skipped teacher intervals.
The disk reference mechanism is complete (E5 passed its registered oracle-state response gate); MNIST E6–E9 and A5–A7 document a negative teacher/guidance handoff.
PixArt-α infrastructure (M2) and E10 established the layout-guidance setting
([E10 confirmation](experiments/E10-pixart-layout-headroom/confirmation-summary.md)); the learned push and its evaluation (E19 onward) lead to the paper above.

## Track map

| Track | Code | Tests | State |
|---|---|---|---|
| Shared infrastructure | `src/guidance_benchmark/core/` | `tests/core/` | CPU policy, devices, provenance, persistence, plotting and shared U-Net |
| Disk mechanism | `src/guidance_benchmark/disk/` | `tests/disk/` | E1–E5 / A1, A3, A4; completed reference mechanism |
| Legacy MNIST | `src/guidance_benchmark/legacy/mnist/` | `tests/legacy/mnist/` | E6–E9 / A5–A7; negative joint handoff |
| PixArt infrastructure | `src/guidance_benchmark/pixart/` | `tests/pixart/` | [M2 complete](experiments/M2-pixart-gad-setup/summary.md); [E10 implementation / submission boundary](experiments/E10-pixart-layout-headroom/README.md) |

`guidance_benchmark.cli` is the public thin dispatcher. Its existing disk and
analysis subcommands remain available. Experiment/analysis records stay in
`experiments/` and `analysis/`. Archived scheduler scripts live in
`scripts/legacy/`; exact historical execution uses the original paths at a
[reproduction tag](docs/REPRODUCING.md), including frozen source hashes.

The [proposal](docs/PROPOSAL.md), [research plan](docs/RESEARCH_PLAN.md),
[stage map](STAGES.md) and [handoff log](UPDATES.md) define the scientific scope.
See [A7](analysis/A7-e9-guidance-diagnosis/summary.md) for the saved-output
guidance diagnosis. E5 establishes relative response improvement for a fixed
window; absolute disk validity remains weak and no inference speedup is claimed.

## Install

Python 3.10–3.13 is supported. Existing light dependencies stay unchanged:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On SCC, use the already validated environment or an available Python/PyTorch
module. Module names and new-track cache locations must be supplied explicitly.
Training and large evaluations use SCC batch jobs, with at most eight allocated
cores. Tiny CPU verification uses two cores and one PyTorch inter-op thread:

```bash
MPLCONFIGDIR=/tmp/grmd-mpl .venv/bin/python scripts/e8_cpu_guard.py --cores 2 --tests
```

Run checks and smokes sequentially. The guard remains at its documented path
because AGENTS.md names it; its implementation now imports the core CPU policy.

## Current entrypoints

```bash
.venv/bin/python scripts/e8_cpu_guard.py --cores 2 --module guidance_benchmark.cli -- --help
.venv/bin/python scripts/e8_cpu_guard.py --cores 2 --module guidance_benchmark.cli -- preview --help
.venv/bin/python scripts/e8_cpu_guard.py --cores 2 --module guidance_benchmark.legacy.mnist.capacity_extension -- --help
```

Generic disk development remains supported. For example, `evaluate` takes a
prediction NPZ with `images` and `sample_ids`, plus a target NPZ with aligned
`targets` and `sample_ids`; outputs include CSR, geometry validity and position
error. Invalid images stay in the CSR denominator. `preview` accepts training
and validation only. Keep official/disk test archives untouched.

The layout comparison uses only temporary synthetic fixtures, with no existing
archive or model reads:

```bash
MPLCONFIGDIR=/tmp/grmd-mpl .venv/bin/python scripts/layout_smoke.py --track disk --output /tmp/disk-smoke.json
MPLCONFIGDIR=/tmp/grmd-mpl .venv/bin/python scripts/layout_smoke.py --track mnist --output /tmp/mnist-smoke.json
```

These are tiny verification pipelines, not scientific experiments. Formal closed
protocols cannot resume against the relocated tree: source/config/spec pins are
intentionally unchanged and reject it. Follow [REPRODUCING](docs/REPRODUCING.md)
for the historical commands and all provenance caveats. Historical reproduction
instructions do not authorize a new run or opening protected splits.

E10 closure: [decision 0002](docs/decisions/0002-pixart-window-response.md) completes the required review. A separately registered fixed-window oracle-response feasibility study may follow; E10 remains full_guidance_only. Approximation and matched-latency claims remain conditional.

[E11 fixed-window response feasibility](experiments/E11-pixart-window-response/README.md) is preregistered, implemented and verified offline; ready for user-side SCC development submission. Initial job8196734 saved teacher pairs but failed sampler consistency before response training. The frozen-loop repair awaits GPU validation/retry; no confirmed response result exists, and approximation/speedup stages remain gated.
