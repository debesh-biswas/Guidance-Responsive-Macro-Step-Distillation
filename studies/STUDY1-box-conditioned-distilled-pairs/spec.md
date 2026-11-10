# STUDY1 — does trained box conditioning survive few-step distillation?

Branch `STUDY1-box-conditioned-distilled-pairs`. New prefix `STUDY` (user request: a study, not an experiment of the main method). Registered before any run. Inference only: no model is trained or fine-tuned.

## Question

When the box is a trained **input** to the model (box-conditioned generation), does box placement hold on a fast few-step version of the same model? This is independent of the project's guidance method, which is on hold.

Background: `studies/STUDY1-box-conditioned-distilled-pairs/literature-report.md` (literature study, same branch). No published work measures box grounding before vs after few-step distillation.

## Pairs

1. **GLIGEN (SD1.4)**, `masterful/gligen-1-4-generation-text-box` @ d2820dc1, fp16 weights, creativeml-openrail-m; fast version = + `latent-consistency/lcm-lora-sdv1-5` @ cf2fced5 (openrail++) with `LCMScheduler`. Runs first.
2. **InstanceAssemble (FLUX)**, FireRedTeam/InstanceAssemble @ 39f98cd, FLUX.1-dev (28 steps) vs FLUX.1-schnell (4 steps), same adapter weights. Starts after the user obtains FLUX.1-dev access; its settings are added to this spec before it runs.

## Runs per pair (same prompts, boxes and initial noise)

| Run | GLIGEN setting |
|---|---|
| slow | default scheduler, 50 steps, CFG 7.5, box active first 30% of steps (`gligen_scheduled_sampling_beta` 0.3, the release default) |
| fast | + LCM-LoRA, LCMScheduler, 4 steps, CFG 1.0, beta 0.3 (box active for int(0.3·4)=1 step) |
| slow_at_4 | as slow but 4 steps: separates “fewer steps” from “distillation” |
| fast_box_all | as fast, beta 1.0 (box active all 4 steps): separates “box read for only one step” from distillation |
| fast_box_off | as fast, beta 0 (box never active): floor |
| slow_box_off | as slow, beta 0: floor for the slow model |
| reference | as slow_box_off, different noise: KID/FID reference |

## Data

813 COCO val2017 prompt+box pairs never used anywhere in the project, built with the project’s existing eligibility rule (`guidance_benchmark.pixart.annotations.records`, seed 20261017): shuffled eligible rows 1024–1215 and 1280–1900 (192 + 621 = 813). The 256-row confirmation set (rows 256–511), training rows and development rows are excluded and checked by code. One initial-noise seed per prompt (SHA256 of `STUDY1|<image_id>|<caption_id>`), shared by every run; the reference run uses a separate seed. Images 512×512.

## Metrics (the project’s frozen evaluator, unchanged)

RT-DETR (correct class, confidence ≥ 0.3) box accuracy at IoU ≥ 0.5 (primary) and 0.3, center-in-box, CLIP score, FID/KID against the reference run (Inception-v3 features), seconds per image.

## Analysis (fixed in advance; descriptive)

Paired prompt bootstrap (10,000 resamples, seed 1) of IoU ≥ 0.5 success differences: fast − slow, slow_at_4 − slow, fast_box_all − fast, fast − fast_box_off. Reading:

- fast ≈ slow: trained box conditioning survives distillation.
- fast ≪ slow and fast_box_all ≈ slow: the drop is from the box being read for too few steps.
- fast ≪ slow and fast_box_all ≪ slow: distillation itself weakens box conditioning.
- slow_at_4 shows what merely using fewer steps does without distillation.

## Resources

GLIGEN: one GPU job (1× 48 GB-class, 8 slots, 4 h walltime), L40S pinned, email begin/end/abort. A short smoke job first (2 prompts per run, ≤ 20 min) to confirm the LoRA loads and measure time and memory. Expected full run about 2–2.5 GPU-h. Outputs under `results/STUDY1-box-conditioned-distilled-pairs/`, one atomic file set per image so a stopped job resumes. User authorized running the GLIGEN pair (“go ahead with everything and start the 2 pair”).

## Addendum A — when the box is read (registered 2026-11-06, after the GLIGEN main runs, before these runs)

Question (user): with the same model, what happens if the box is applied only part-way through generation? This mirrors the main project's guidance window (teacher timesteps 674→494), which sits mid-generation.

Method: GLIGEN's box layers (gated self-attention) are switched on only for a chosen set of sampling steps. A forward pre-hook sets them on or off from the current step index; the pipeline's own schedule is neutralised with `gligen_scheduled_sampling_beta=1.0`. Same 813 prompts, the same initial noise, sampler, steps and CFG as the matching main run; no model change.

| Run | Model | Box active at (0-indexed steps) |
|---|---|---|
| slow_mid | slow, 50 steps | 15–29 (the middle 30%) |
| slow_late | slow, 50 steps | 30–49 |
| slow_pixart_window | slow, 50 steps | steps whose timestep is within [494, 674] |
| fast_mid | fast, 4 steps | 1 |
| fast_late | fast, 4 steps | 2–3 |

Reported like the main runs; paired bootstrap of IoU≥0.50 for each new run against `slow` (slow_*) or `fast_box_all` (fast_*). Descriptive; no thresholds.

## Addendum B — FLUX pair settings (registered 2026-11-06, before any FLUX run)

- **Code and weights:** InstanceAssemble code @ 39f98cd (unchanged, imported from `third_party/`), weights `FireRedTeam/InstanceAssemble` @ ef39f02e (`flux/`, Apache-2.0); `layout.pth` verified to load with `weights_only=True` (24 tensors, 98.5M params).
- **Base models:** FLUX.1-dev @ 3de623fc (non-commercial licence) and FLUX.1-schnell @ 741f7c3c (Apache-2.0), diffusers-format files only.
- **Environment:** generation in `.venv-ia` (diffusers 0.33.1, transformers 4.51.3, torch 2.8.0, as InstanceAssemble pins); scoring in the unchanged `.venv-t2i` frozen evaluator. Images are generated at 1024² and downsized (Lanczos) to 512² for scoring; boxes are scaled ×2 to the 1024² canvas.
- **Runs** (same prompts and initial noise; release defaults: `layout_scale` 1.0, guidance 3.5 for dev):

| Run | Setting |
|---|---|
| dev | FLUX.1-dev, 28 steps, box first 30% (8 steps) |
| schnell | FLUX.1-schnell, 4 steps, box first 30% (1 step) |
| dev_at_4 | FLUX.1-dev at 4 steps |
| schnell_box_all | schnell, box all 4 steps |
| schnell_box_off | schnell, layout given but `grounding_ratio` 0 (layout_scale 0 from the first step; see note) |
| reference | dev, `grounding_ratio` 0, reference noise (KID/FID reference) |

- **Prompts:** the first N of the 813 study rows, in their fixed order (N recorded at submission). The analysis is as in the main spec; contrasts are schnell−dev, dev_at_4−dev, schnell_box_all−schnell and schnell−schnell_box_off.
- **Resources:** one 80 GB GPU (A100/H200; the release loader briefly holds two transformer copies), 8 slots × 12 GB, email begin/end/abort. Smoke test (N=2) first.

Note (2026-11-06, after the smoke tests, before any full FLUX run): InstanceAssemble's transformer fails when `layout=None`, so "box off" is implemented with the release's own off-switch, `layout_scale = 0` at every step (`grounding_ratio` 0). That is the same mechanism the release uses to end grounding after 30%. Smoke timing on an H200: about 7 s per FLUX-dev image at 1024², 28 steps. The full job is pinned to H200 with an 8 h limit.
