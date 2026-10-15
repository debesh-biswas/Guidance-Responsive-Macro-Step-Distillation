# Guidance-Response Benchmark

An initial guidance-responsive macro-step distillation experiment: a deterministic positioned-disk benchmark, compact rectified-flow teacher, and internal-guidance response baselines.

The benchmark isolates control mechanics before training a student or moving to complex images.

## E9: fifty more MNIST teacher epochs

The [E9 protocol](experiments/E9-mnist-150-epochs/spec.md) continues both E8
teachers from100 to150 with full optimizer/EMA/RNG recovery and unchanged frozen
E6 evaluation. E8 and its negative results stay intact. See the [E9 run guide](experiments/E9-mnist-150-epochs/README.md)
for submission/restart instructions. One GPU, eight cores, twelve-hour limit;
about2–4h on a comparable V100. Real confirmation requires separate approval.

## MNIST transition (E6)

The registered [E6 protocol](experiments/E6-mnist-teacher-calibration/spec.md)
trains separate guidance/evaluation classifiers and compares rectified-flow
with DDPM training plus deterministic DDIM sampling. Digit-class success,
recognition confidence, independent pixel-manifold quality/recall and diversity
are reported separately. These are quality proxies, not a definitive validity
checker. A response model is a later experiment, gated on teacher calibration.

Prepare only the two official training resources; this downloader does not
fetch official test files:

```bash
.venv/bin/python -m guidance_benchmark.mnist_data --output data/mnist
qsub -P cs505am -v GRMD_REPO=/absolute/repository/path scripts/run_e6_scc.sh
```

Run heavy work on SCC only. Epoch and completed-unit checkpoints are under
`results/E6-mnist-teacher-calibration/`; restarting the same script resumes after
validating execution sources, the specification, configuration and inputs.
Begin/end/abort email is enabled. Reports are generated in `reports/`, with
raw outputs and fixed-order sample grids under the results directory. The
official MNIST test set and disk test archives remain untouched.

E8's [capacity-teacher implementation](experiments/E8-mnist-capacity-teacher/README.md)
was tested after the [A6 saved-output diagnosis](analysis/A6-e7-quality-diagnosis/summary.md).
It uses a new 6,469,889-parameter U-Net and leaves all E1–E7 paths unchanged.
Job 8118391 completed, but neither teacher passed the frozen quality floor;
see [generated E8 results](experiments/E8-mnist-capacity-teacher/summary.md).
Guidance and confirmation were skipped. No follow-on job is authorized.

E6 failed its development quality gate. The registered
[E7 duration study](experiments/E7-mnist-longer-training/spec.md) now compares
exact EMA snapshots at 20/50/100 epochs for both teachers, keeping the E6
classifiers, quality gates and samplers frozen. It opens confirmation only for
an eligible longer-training selection and does not train a response model.

```bash
qsub -P cs505am -v GRMD_REPO=/absolute/repository/path scripts/run_e7_scc.sh
```

E7 keeps atomic epoch recovery and all milestone checkpoints under
`results/E7-mnist-longer-training/`. Reports are generated at
`reports/e7-mnist-longer-training.json` and `.md`. Estimated runtime is
20--60 minutes after scheduling, with a four-hour limit and begin/end/abort email.

## Install locally

Python 3.10–3.13 is supported.

Using `uv`:

```bash
UV_CACHE_DIR=/tmp/uv-cache uv sync --python 3.13
```

Using a standard virtual environment:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Verify the installation:

```bash
python -c "import numpy, matplotlib, torch; print(torch.__version__)"
python -m unittest discover -s tests -v
```

### Apple Silicon

The M5 Pro is sufficient for dataset generation, evaluation, and the first small teacher/student experiments. PyTorch can use Apple's Metal backend when it is available:

```bash
python -c "import torch; print('MPS available:', torch.backends.mps.is_available())"
```

Use `device = "mps"` in later training code when this prints `True`. Keep a CPU fallback because some PyTorch operations may not have an MPS implementation.

## Install on the BU SCC

BU recommends keeping custom environments in project storage rather than the small home directory. Replace the placeholders below with your SCC project and username.

```bash
ssh <username>@scc1.bu.edu
cd /projectnb/<project>/<username>
git clone <repository-url> guidance-response
cd guidance-response

module avail python
module load python/<available-version>
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Before installing for GPU training, check BU's current PyTorch modules and examples because the available Python, CUDA, and PyTorch versions change:

```bash
module avail pytorch
qgpus
```

If you use an SCC-provided PyTorch module, load that module before creating the environment and follow its displayed version requirements. Otherwise, select the CUDA-specific PyTorch install command from the official PyTorch installer, then install this project.

GPU work must run through an SCC compute job rather than on a login node. A minimal future job script will follow this shape:

```bash
#!/bin/bash -l
#$ -P <project>
#$ -N guidance-response
#$ -j y
#$ -l h_rt=04:00:00
#$ -l gpus=1
#$ -l gpu_memory=16G

module load python/<same-version-used-for-the-environment>
source /projectnb/<project>/<username>/guidance-response/.venv/bin/activate
cd /projectnb/<project>/<username>/guidance-response

python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
gr-benchmark train-teacher --data data/benchmark --checkpoint artifacts/teacher.pt --epochs 20 --device cuda
```

Submit it with `qsub <script-name>`. Confirm current GPU types and limits with `qgpus` before choosing memory or GPU-specific constraints. BU's maintained references are the [SCC PyTorch examples](https://rcs.bu.edu/examples/machine_learning/pytorch/) and [machine-learning guidance](https://rcs.bu.edu/examples/machine_learning/).

## Generate the benchmark

```bash
uv run gr-benchmark generate --output data/benchmark
uv run gr-benchmark preview --data data/benchmark --split validation --output reports/validation.png
```

Generation writes 10,000 training, 1,000 validation, and 2,000 test samples. Images are 32×32 float32 arrays in `[0,1]`. Each split includes centers, radii, stable sample IDs, and its seed. Validation and test target positions are stored separately.

The preview command accepts only training and validation splits.

## Evaluate predictions

Predictions are a compressed NumPy archive containing:

- `images`: shape `(N, 32, 32)`
- `sample_ids`: shape `(N,)`

Target archives contain matching `targets` and `sample_ids`. IDs must be identical and in the same order.

```bash
uv run gr-benchmark evaluate predictions.npz \
  --targets data/benchmark/validation_targets.npz \
  --output reports/evaluation.json
```

The report includes constraint satisfaction with a 95% Wilson interval, valid-image rate, position error among valid images, disk geometry summaries, and within-target pixel variance when repeated targets are present. Invalid and missing objects remain in the CSR denominator.

## Differentiable guidance

`guidance_benchmark.guidance.position_loss` computes a smooth centroid loss in PyTorch. It accepts `(N, 1, H, W)` or `(N, H, W)` images and normalized `(x, y)` targets of shape `(N, 2)`.

## Tests

```bash
uv run python -m unittest discover -s tests -v
```

The evaluator uses fixed thresholds documented in its JSON output. Keep the final test split untouched until the method and thresholds are frozen.

## Stage 3 handoff

Stage 3 starts with a compact rectified-flow teacher. The same training code automatically supports Apple MPS, NVIDIA CUDA, and CPU.

Train locally on Apple Silicon:

```bash
gr-benchmark train-teacher \
  --data data/benchmark \
  --checkpoint artifacts/teacher.pt \
  --epochs 20 \
  --batch-size 128 \
  --device mps
```

Generate samples with a 50-step deterministic teacher trajectory:

```bash
MPLCONFIGDIR=/tmp/matplotlib gr-benchmark sample-teacher \
  --checkpoint artifacts/teacher.pt \
  --output artifacts/teacher_samples.npz \
  --report reports/teacher_samples.json \
  --preview reports/teacher_samples.png \
  --count 256 \
  --steps 50 \
  --device mps

cat reports/teacher_samples.json
open reports/teacher_samples.png
```

On the SCC, use the same commands with `--device cuda`. The first empirical checkpoint is at least 90% valid disks with broad coverage of the supported 5×5 position grid. If this fails, improve the teacher before implementing guidance or distillation.

After the teacher clears that checkpoint, generate teacher trajectories while preserving benchmark split IDs and verify that a single internal intervention improves constraint satisfaction.

Run the paired teacher-intervention experiment from identical initial noise:

```bash
MPLCONFIGDIR=/tmp/matplotlib gr-benchmark guide-teacher \
  --checkpoint artifacts/teacher.pt \
  --targets data/benchmark/validation_targets.npz \
  --count 256 \
  --steps 50 \
  --intervention-time 0.5 \
  --guidance-strength 200 \
  --device mps
```

The red crosses in `reports/teacher_guidance.png` mark target centers. Strength 200 is the initial validation-calibrated value; keep the test targets untouched.

Fit a scalar response baseline on 128 validation examples, then compare it with no correction, identity correction, and the oracle continuation on disjoint validation examples across three seeds:

```bash
MPLCONFIGDIR=/tmp/matplotlib gr-benchmark compare-responses \
  --checkpoint artifacts/teacher.pt \
  --targets data/benchmark/validation_targets.npz \
  --calibration-count 128 \
  --target-offset 128 \
  --count 128 \
  --seeds 29 31 37 \
  --steps 50 \
  --intervention-time 0.5 \
  --guidance-strength 200 \
  --device mps
```

This writes the complete per-seed and aggregate metrics to `reports/response_baselines.json` and a four-way preview to `reports/response_baselines.png`. Use `--device cuda` on the SCC.

Research positioning and the current novelty verdict are in [docs/RESEARCH_BRIEF.md](docs/RESEARCH_BRIEF.md).

## Stage 4: oracle-state response

The registered protocol is in `experiments/E1-oracle-response/spec.md`. A tiny
local smoke run can use `train-response` with `--train-limit`, one epoch, and
two teacher steps. Formal E1 runs on SCC with the versioned job script:

```bash
mkdir -p runs
qsub -P <project> -v GRMD_REPO=/projectnb/<project>/<username>/guidance-response scripts/run_e1_scc.sh
```

Use the Python/CUDA environment prepared for this repository before submission.
The `runs/` directory must exist before submission because Grid Engine opens the
combined job log before the script starts. The job script routes that log into
the ignored directory so scheduler output does not mark the Git tree dirty.
The script recreates the teacher, trains the response model, and evaluates all
registered baselines on validation rows 200–999. Keep the generated checkpoints
and reports outside Git; record the returned scheduler job ID in `UPDATES.md`.

## A1: E1 validity analysis

After E1, replay the fixed validation evaluation to produce per-sample validity
diagnostics without retraining either model:

```bash
mkdir -p runs
qsub -P <project> -v GRMD_REPO=/projectnb/<project>/<username>/guidance-response scripts/run_a1_scc.sh
```

The analysis writes its full CSV, JSON, and figure under ignored runtime
directories. After the job completes, generate the small versioned summary:

```bash
gr-benchmark summarize-a1-validity
```

A1 uses validation rows 200–999 and seeds 29, 31, and 37. It does not load the
test archives, retrain a checkpoint, reopen E1, or authorize approximate-state
work.

## E2: structure-aware response repair

The registered E2 protocol is in
`experiments/E2-structure-aware-response/spec.md`. Its SCC entrypoint generates
the fresh confirmation targets, trains all fixed structure-loss candidates from
shared response pairs, performs development-only selection, and opens the
confirmation archive only when an eligible checkpoint exists:

```bash
mkdir -p runs
qsub -P <project> -v GRMD_REPO=/projectnb/<project>/<username>/guidance-response scripts/run_e2_scc.sh
```

If development selection fails, the job exits successfully after writing the
complete candidate histories and does not run confirmation. After a completed
confirmation, generate the small versioned result summary with
`gr-benchmark summarize-e2`.
