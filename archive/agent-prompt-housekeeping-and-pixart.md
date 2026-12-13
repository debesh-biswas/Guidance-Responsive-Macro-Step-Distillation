# Next phase: repository housekeeping, close the MNIST track, start the PixArt-α track

You are the coding agent for the Guidance-Responsive Macro-Step Distillation repository. Read `AGENTS.md` fully, then `UPDATES.md` newest-first, before doing anything. All rules there still apply:

- hypothesis first and pre-registered specs
- one work unit per branch, merged before the next
- the `UPDATES.md` handoff before every commit and merge
- SCC batch jobs only, submitted by the user
- never more than eight CPU cores; run checks sequentially under the two-core guard
- no invented cluster paths, queues or limits

You may commit, merge and push branches for each unit as the workflow requires. Never force-push, rewrite history, or delete branches or results.

This prompt covers four work units, in order. **Stop at every STOP marker** and report to the user. Do not continue past it without their reply.

---

## Part 1 — Why we are doing this

### Where the project stands

- **Disk benchmark (E1–E5): complete, and the core mechanism result.** E4 established that a hidden-time intervention gives usable control. E5 showed that a learned response model given the true intermediate (oracle) state beats the simple corrections:
  - response MSE 0.029 vs 0.059
  - CSR 36.9% vs 2.5%
  - validity preserved
- **MNIST track (E6–E9, A5–A7): closed as a documented negative result.**
  - E9's RF teacher reaches 80.7% unguided quality.
  - A7 showed that guidance on this teacher is ineffective, not just costly. At the strongest setting, CSR moves only from 7.8% to 14.1% while quality falls from 80.7% to 62.2%. Endpoints move a lot (pixel RMS 0.37) but the class barely changes.
  - Single-time class guidance on a small MNIST teacher is a poor fit. Class identity is a global, semantic change. The disk task worked because its guidance was local and geometric.
  - Every MNIST step has stalled on a prerequisite unrelated to the research question.
- **The novelty threat is GAD** ("Restoring Initial Noise Sensitivity in Text-to-Image Distillation via Geometric Alignment", arXiv 2606.01651, ICML 2026).
  - GAD trains few-step students to match the teacher's finite-difference response to input perturbations.
  - It steers only through the *initial noise*. It never applies guidance inside an interval the student skips; that is our claimed difference.
  - The only setting with public code is PixArt-α + TDM, so that is the only place we can compare directly:
    - Code: `github.com/Hannah1102/GAD`, MIT licence, script `train_gad_distillation.py`.
    - Checkpoint: `Hannah1102/GAD-PixArt-XL-2-512x512`.

### What we will do and why

Move the real-image work to PixArt-α at 512px:

- **Teacher:** PixArt-α XL-2 sampled in 20 steps. It is strong, open and ungated.
- **Students:** two 4-step students.
  - The public GAD student.
  - A matched plain-TDM student that we retrain with GAD switched off (`--lambda_nsp 0`). No TDM PixArt checkpoint is public.
- **Guidance:** box/layout guidance, the real-image analogue of the disk task: put this object in this box.
- **First gate:** the E4-style headroom gate. Does a single layout nudge at a hidden time actually work in the teacher? Only then do we build the oracle-state response model, the E5 analogue on PixArt, and compare it against "GAD student + naive guidance".

Background research is in the repo, untracked:

- `reports/GAD paper code and reproducibility.md`
- `research_notes/GAD paper code and reproducibility/` (three notes)

Read them before Part 4. Commit them under `docs/research/` as part of Unit 3 if they are not already tracked.

---

## Part 2 — Unit 1: `REFACTOR2-repo-layout` (housekeeping)

`REFACTOR1` is already used; allocate `REFACTOR2` in `UPDATES.md`.

### Goal

Organise the code so the active work is easy to find and closed work moves under `legacy`, while everything remains runnable and historical results stay reproducible.

**This is a behaviour-preserving refactor.** No scientific change: no gate, metric, seed, config or numeric output may change.

### Step 0 — Inventory (no moves yet)

1. Build a table of every file in:
   - `src/guidance_benchmark/` (currently ~25 modules)
   - `scripts/`, `tests/`, `tasks/`, `docs/`, `experiments/`, `analysis/`
2. For each file record:
   - what imports it
   - which experiments or analyses use it
   - which job scripts call it
   - whether any experiment's provenance or source-hash pinning references its path
3. Classify each file as one of:
   - **core:** used by more than one track
   - **disk:** the E1–E5 / A1–A4 track. This is completed but is the reference mechanism, so it is *not* legacy.
   - **mnist-legacy:** E6–E9, A5–A7 (`mnist*`, `capacity_*`, `cpu_budget` if MNIST-only, `*_saved_diagnosis`, and so on)
   - **dead:** nothing references it

   Decide from the import graph, not from names.
4. Find every place that pins or verifies source hashes or file paths, such as protected-file lists, execution-source manifests, resume validation and `verification.json` files.

   **Moving a file changes its path. Frozen checks must not be weakened, edited to pass, or re-pinned silently.**

### Target layout

Adjust only if the inventory gives a concrete reason, and record it.

```text
src/guidance_benchmark/
  core/            shared: provenance/run context, seeding, checkpoint I/O, devices, CPU guard
  disk/            E1–E5 benchmark: data, evaluation, teacher, guidance, response, window_response, headroom, ...
  legacy/
    mnist/         E6–E9 + A5–A7 modules, unchanged in behaviour
  cli.py           keep a thin dispatcher; legacy subcommands still available
scripts/
  active/          job scripts for current work (empty until PixArt)
  legacy/          run_e1..e9 and run_a* scripts, updated to new module paths
tests/
  core/  disk/  legacy/mnist/
experiments/, analysis/    leave in place (they are records, not code); add a STATUS line to each spec/summary header: completed / closed-negative / superseded
docs/              keep; move superseded plans (docs/superpowers/plans, tasks/plan.md, tasks/todo.md) to docs/archive/ with a one-line note on what superseded them
```

### Rules for "legacy but still runnable"

1. **Tag before moving.** On the current `main` head, create an annotated tag per completed experiment and analysis, pointing at the commit its results were produced from. Take that commit from `UPDATES.md`, not from guesses.
   - Name them `exp/E1-final` … `exp/E9-final` and `analysis/A1-final` … `analysis/A7-final`.
   - Skip numbers that were never allocated, such as A2 if it isn't an analysis, and note why.
   - Exact historical reproduction is then `git checkout <tag>`. Write this into a new `docs/REPRODUCING.md`, with one row per experiment: tag, job script, command, inputs.
2. **After the move, every module must still import, and every CLI subcommand and `python -m` entrypoint must still parse.**
   - Add one test that walks the package and imports every module, including legacy.
   - Add one test that runs `--help` for every subcommand and module entrypoint.
3. **Fix imports by moving them, not with shims.**
   - Update the `-m` paths in the legacy job scripts.
   - Only if an import path is referenced by a frozen artifact you must not edit, leave a minimal re-export at the old path with a `# legacy path kept for <artifact>` comment.
4. **Path-based source-hash checks will fail from the new layout. That is correct behaviour.**
   - Do not edit pinned hashes.
   - Make resume/execute paths of closed experiments fail fast with a clear message naming the tag to check out.
   - Record this in `docs/REPRODUCING.md` and `UPDATES.md`.
5. **Do not touch:**
   - generated results, reports and figures
   - specs' registered content, except the added STATUS header line
   - `.env`
   - ignored runtime data
6. **Verification:**
   - The full test suite must pass with the same count plus the new tests, run sequentially under the two-core guard.
   - Ruff lint and format must pass.
   - Run one cheap disk-track smoke command end to end. Compare its output hash with the same command at the pre-move tag. Do the same for one legacy MNIST smoke command on tiny inputs, CPU only.
7. Update `README.md`, `STAGES.md` and `pyproject.toml` (description, package paths) to the new layout. The README should open with the current state in five lines, then the track map: core, disk, legacy MNIST, upcoming PixArt.

**STOP:** before merging, show the user:
- the classification table
- the before and after tree
- the list of tags
- test results

Merge after they confirm.

---

## Part 3 — Unit 2: `DOC1-close-mnist-track`

A small docs-only unit:

1. **`docs/decisions/0001-close-mnist-track.md`:** a decision record covering:
   - E6–E9 and A5–A7 outcomes with numbers from the committed reports. Do not hand-type them; generate or copy them from those reports.
   - The A7 interpretation: guidance is ineffective, not a teacher failure.
   - That E9's 150 epochs was its own registered unit, so the extension is not post-hoc.
   - The known E9 population-vs-sample std discrepancy, already disclosed by A7.
   - Why we move to PixArt rather than fixing MNIST guidance.
   - What would reopen the track. For example, if PixArt layout guidance fails the headroom gate for reasons that a cheap MNIST variant could isolate, such as a noise-trained guidance classifier or guidance applied over a step window.
2. **`docs/RESEARCH_PLAN.md`:** mark the MNIST stages closed and link the decision record. Add the PixArt track as the next stage, with "spec pending".
3. **`STAGES.md`:**
   - Stage 4 (true intermediate state) is complete on disks via E5.
   - Stage 4 on real images is the PixArt track.

No code changes. Merge after verification.

---

## Part 4 — Unit 3: `M2-pixart-gad-setup` (infrastructure, no science yet)

### Goal

A pinned, reproducible PixArt-α + GAD/TDM environment. One SCC timing and memory smoke job. A written account of the student's timestep schedule.

### Third-party code

- Do **not** copy `train_gad_distillation.py` into `src/`. It is MIT-licensed, but it derives from TDM (`github.com/Luo-Yihong/TDM`), which has **no licence file**.
- Add `scripts/active/fetch_third_party.sh`. It clones GAD at a pinned commit into git-ignored `third_party/GAD/` and verifies the commit hash. The latest commit known to us is `f49dfd7f` (2026-08-26); verify it and pin the full SHA.
- Record the source, licence and commit in `docs/PROVENANCE.md`. Create that file if needed and list every model, dataset and code dependency for this track there.

### Environment

- Use a separate environment for this track, e.g. `.venv-t2i`, so the disk and legacy tracks keep their light dependencies.
- Pin what GAD pins:
  - diffusers 0.35.2
  - transformers 4.57.1
  - accelerate 0.32.0
- Choose and pin a torch version compatible with SCC CUDA. Leave the CUDA module name as TBD for the user.
- Record the dependency decision in `UPDATES.md`. These are new dependencies and the user authorised them for this track.
- Model weights go to SCC storage, never into git:
  - `PixArt-alpha/PixArt-XL-2-512x512`: openrail++; transformer 2.45 GB, T5-XXL ~19 GB fp32
  - `Hannah1102/GAD-PixArt-XL-2-512x512`
- The Hugging Face cache path on SCC is **TBD: ask the user**. Read it from an env var such as `HF_HOME`, set in the job script from a user-provided value.

### Prompts data

- Use **COCO 2017 annotations only** (captions + instances; no images needed for training). Do not use JourneyDB, which is gated.
- Add a data-prep script that writes deterministic, hashed prompt files:
  - `train_prompt.jsonl` from train2017 captions, in GAD's expected format (field `prompt`, `text` or `caption`).
  - Frozen **selection** and **confirmation** lists from val2017.
    - Each entry is a caption that names a COCO category present exactly once in the image, plus that object's box, rescaled to 512×512.
    - Use a fixed seed, a box-area range and the caption-matching rule. Write all three down in the M2 README.
- Record the licences: COCO annotations are CC BY 4.0. Images are not used.

### SCC job scripts

- Pattern them on `scripts/legacy/run_e9_scc.sh`:
  - `gpus=1`, `omp 8`, email `-m bea`, `h_rt=12:00:00`
  - `-l gpu_memory=48G`, so any 48 GB+ card qualifies: L40S, L40, A40, A6000, RTX6000ada, RTX8000, A100-80G, H200
  - print `nvidia-smi` at start
- All training is **single-GPU**.

### Smoke job

Teacher and student only. No guidance and no response model.

1. Run `train_gad_distillation.py` for 20 iterations twice, once with `--lambda_nsp 1.0` and once with `--lambda_nsp 0`. Use the paper's Table 11 setting:
   - batch 64 per GPU, FP16
   - LR 4e-6, AdamW (0.9, 0.999)
   - h = 0.01, λ = 1.0
2. For each run, record:
   - s/iter
   - peak GPU memory
   - GPU model
   - whether T5 sits on the GPU
3. If batch 64 runs out of memory, apply these in order, recording each change:
   - precomputed T5 embeddings
   - 8-bit Adam
   - gradient checkpointing
   - batch 32
4. Sample 8 fixed prompts with:
   - the 20-step teacher
   - the GAD 4-step student (guidance_scale 0)
   - our 20-iteration TDM checkpoint, only to prove the pipeline. Do not judge its quality.
5. Save grids and a JSON run record covering everything `AGENTS.md` requires.

### Written analysis

Also read the GAD script and answer in `experiments/M2-pixart-gad-setup/README.md`:

- The student's 4 timesteps and the teacher's 20, on the same time axis. Exactly which teacher steps fall inside each student interval: these are our hidden times.
- How CFG enters training. The code has a `(cfg−1)(dt_cond − dt_uncond)` term and the README uses `--cfg 4.5`. Confirm the student has CFG baked in and samples with guidance 0.
- Where the GAD loss is applied: which states, which form, and how v is drawn and scaled.
- The three conflicting configs: paper Table 11, the GAD README, and the TDM paper. Recommend one for our training runs, with reasons.

### Before the user submits

**STOP:** give the user:
- the exact `qsub` command
- what to check before submitting:
  - the weights are downloaded to the cache path they chose
  - `.venv-t2i` is built
  - third_party is fetched
- the expected runtime of the smoke job. Use the research estimates (TDM+GAD 2K iterations ≈ 2.2 h A100 to ≈ 5.5 h A40) scaled to 20 iterations plus model load.

After the user reports the job ID and log, record actuals in `UPDATES.md` and finish the unit.

---

## Part 5 — Unit 4: `E10-pixart-layout-headroom` (spec first)

Confirm the next free E number from `UPDATES.md`; E9 is the last used.

### Hypothesis

A single layout-guidance intervention, applied to the PixArt-α teacher at a hidden time inside one student interval, moves the named object into its target box (control success) without unacceptable loss of image quality. This mirrors E4.

### Protocol to register

Write `experiments/E10-.../spec.md` and commit it **before** any implementation run.

**Guidance**
- Training-free cross-attention layout guidance, following BoxDiff / Chen et al. 2024 (WACV) layout guidance. Cite them accurately from primary sources.
- The energy is the share of the object token's cross-attention mass outside its box. Apply a gradient step on the latent at hidden time t.
- Register exactly which attention layers, token handling, normalisation and step rule are used.
- **Lesson from A7:** the guidance signal (attention) and the evaluator (an external detector) must be independent.

**Grid**
- Hidden times: the teacher steps inside student intervals, from M2.
- Strengths: register a fixed grid of about 12 settings, like E4.
- Also include an "all steps in the interval" arm and an "unguided" control. This gives the same outcome categories as E4: `hidden_intervention_viable` / `full_guidance_only` / `no_useful_control`.

**Metrics**
- **Control success:** an external open detector, chosen for a research-compatible licence and recorded in PROVENANCE. Success means the detection of the target category has IoU ≥ a registered threshold with the target box.
- **Attention-in-box:** a diagnostic only.
- **Quality:** CLIP score, plus FID or KID against the teacher's own unguided samples. Use a small N for development; register N.
- **Cost:** steps and latency.
- **Variance:** report mean ± sample std over 3 generation seeds. Use sample std (ddof=1) and state it. The E9 mismatch must not recur.

**Splits**
- Development uses the frozen selection list.
- Confirmation is opened once, for the selected setting, only if the selection passes.

**Pass rule**
- Register thresholds in the E4 style: a control-success gain over unguided plus a quality floor or margin. Choose the numbers from E4's logic and the detector's measured noise, and fix them before running.

**Outcome branches**
Fixed in advance:
- **Viable:** the next unit is the oracle-state response experiment.
- **Full-guidance only, or no useful control:** stop, and write a decision record. Revisit the guidance method, or the novelty case against FMRG/GAD, per `docs/RESEARCH_BRIEF.md`.

**Budget**
- Estimate GPU-hours from M2's measured teacher speed.
- The teacher-only grid is cheap compared with training. A 30K FID reference set is **not** needed here.

**STOP:** show the spec to the user for approval before committing it as registered. They choose the final thresholds.

Then:
1. Implement with tests at the lowest useful layer: energy on synthetic attention maps, box rescaling, detector-match logic.
2. Smoke the implementation locally on CPU with a tiny or stub model.
3. Prepare the job script, and STOP for the user to submit.

---

## Later units — context only; do not start these

1. **Plain-TDM baseline student retrain.** Same script, `--lambda_nsp 0`, with the config recommended in M2. Single GPU, one 12 h job, checkpoint every ~250 iterations. Generate the teacher reference set once, sharded and resumable, for FID against the teacher.
2. **Oracle-state response experiment (the E5 analogue).**
   - Data: start the teacher from the student's state at the start of an interval, apply guidance at the hidden time, and record the oracle state there plus the response, i.e. guided minus unguided interval end.
   - Response model: a small conv net on 4×64×64 latents. Inputs: interval-start state, oracle state, guidance gradient, strength and times. Output: the predicted response.
   - Arms:
     1. none
     2. naive gradient at the student state
     3. GAD student + naive
     4. our response model on both students
     5. the teacher with real guidance (ceiling, ~5× compute)
   - Pass rule: beat naive and GAD+naive on response MSE and control success, with quality within tolerance, over 3 seeds.
3. **Stage 2.** Replace the oracle state with a cheap estimate.

## Reporting back after each unit

Report in five lines or fewer:
- what changed
- verification results
- any deviation from this prompt and why
- the exact next step
- whatever the user must do (submit, approve, provide a path)
