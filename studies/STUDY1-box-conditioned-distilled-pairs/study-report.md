# STUDY1: does box control survive few-step distillation?

Study report, 2026-11-10. Branch `STUDY1-box-conditioned-distilled-pairs`. Inference only: no model was trained or fine-tuned.

## Why this study was run

The main project found that **training-free box guidance** works on the slow PixArt-α teacher (66% of objects placed in the box) but is mostly lost in its fast 4-step distilled student (17%). The explanation is that the guidance acts at steps the student skips.

The professor asked a related question: **do existing models that take the box as an input (box-conditioned generation) keep working when distilled to a few steps?** If they do, the problem in the main project is specific to *guidance*, not to distillation in general.

A literature search (`literature-report.md`, `research-notes/`) found **no published measurement** of box placement for the same box-input model before and after few-step distillation. Two public pairs were testable:

| Pair | Slow model | Fast model | Box input |
|---|---|---|---|
| GLIGEN (SD1.4) | 50 steps (PNDM, CFG 7.5) | + LCM-LoRA, 4 steps | box tokens read by trained gated-attention layers |
| InstanceAssemble (FLUX) | FLUX.1-dev, 28 steps | FLUX.1-schnell, 4 steps | box tokens read by trained layout attention; same adapter weights on both |

## How it was tested

- **Prompts:** 813 COCO val2017 prompt + box pairs never used anywhere else in the project. The closed confirmation set was excluded and this was checked in code. One object and one box per prompt.
- **Noise:** every run of a pair starts from the same initial noise per prompt.
- **Scoring:** the project’s frozen evaluator, unchanged:
  - RT-DETR detector: correct class, confidence ≥ 0.3;
  - **box accuracy** = IoU ≥ 0.5 with the target box (also IoU ≥ 0.3 and center-in-box);
  - CLIP score;
  - KID/FID against box-off reference images.
- **Statistics:** paired prompt-level bootstrap, 95% intervals, 10,000 resamples.
- **Integrity:** every setting was registered in `spec.md` before running.
- **Compute:**
  - GLIGEN: L40S, 66 + 64 min (main and timing runs);
  - FLUX: H200, 5.2 h.

## Experiments and results

### 1. GLIGEN: slow vs fast

| Run | Box accuracy (IoU ≥ 0.5) | CLIP | KID ×10³ | Time per image |
|---|---|---|---|---|
| Slow, 50 steps (box active first 30% of steps, release default) | **90.4%** | 0.307 | 0.17 | 1.18 s |
| Fast, LCM 4 steps (default: box active 1 of 4 steps) | 68.8% | 0.298 | 2.25 | 0.15 s |
| Fast, box active all 4 steps | **91.9%** | 0.292 | 2.44 | 0.16 s |
| Slow model run at only 4 steps (no distillation) | 53.1% | 0.289 | 24.21 | 0.15 s |
| Fast, box off | 11.6% | 0.300 | 1.81 | 0.15 s |
| Slow, box off | 11.9% | 0.313 | −0.41 | 1.08 s |

**Paired differences:**
- fast − slow: **−21.6** points [−24.8, −18.6];
- fast with box at all steps − fast: **+23.1** [+20.2, +26.3];
- slow at 4 steps − slow: **−37.3** [−40.8, −33.7].

**Takeaway:** the default drop comes only from GLIGEN reading the box in the first 30% of steps, which is 1 step out of 4. Reading it at every fast step recovers slow-model placement completely. Distillation itself does not break box conditioning.

### 2. GLIGEN: when the box is read (timing)

The same models, with the box layers switched on only for one part of generation:

| Box active during | Slow (50 steps) | Fast (4 steps) |
|---|---|---|
| start | **90.4%** (first 30%) | **91.9%** (all steps) / 68.8% (step 1 only) |
| middle | 46.4% (middle 30%) | 49.6% (step 2 only) |
| the main project’s guidance window (timesteps 674 → 494) | **35.8%** | — |
| late | 14.5% (last 40%) | 19.7% (steps 3–4) |
| never | 11.9% | 11.6% |

**Paired differences vs box from the start:**
- middle: −44.0 points [−47.8, −40.2];
- 674 → 494 window: −54.6 [−58.2, −51.0];
- late: −75.9 [−79.0, −72.8].

Image quality was unchanged.

**Takeaway:** where an object goes is decided early. Box information that only arrives in the middle (the same window the main project’s guidance acts in) recovers less than half of the effect.

### 3. InstanceAssemble: FLUX.1-dev vs FLUX.1-schnell

| Run | Box accuracy (IoU ≥ 0.5) | CLIP | KID ×10³ | Time per image |
|---|---|---|---|---|
| FLUX-dev, 28 steps (box first 30% = 8 steps) | 70.5% | 0.313 | 4.11 | 8.1 s |
| **FLUX-schnell, 4 steps (box 1 step)** | **77.9%** | 0.317 | 4.99 | 1.3 s |
| schnell, box all 4 steps | 73.4% | 0.308 | 10.31 | 1.3 s |
| dev at only 4 steps | 61.7% | 0.310 | 13.14 | 1.3 s |
| schnell, box off | 14.5% | 0.317 | 0.46 | 1.3 s |
| reference (dev, box off) | 17.7% | 0.312 | — | 7.9 s |

**Paired differences:**
- schnell − dev: **+7.4** [+4.1, +10.8];
- schnell with box at all steps − schnell: −4.4 [−6.5, −2.5];
- dev at 4 steps − dev: −8.7 [−11.9, −5.5].

**Takeaway:** the distilled FLUX model follows the box at least as well as the slow one.

## Conclusions

1. **Box conditioning survives few-step distillation** in both pairs, as long as the box is read at a step the fast model actually takes (GLIGEN 90.4% → 91.9%; FLUX 70.5% → 77.9%).
2. **Distillation is what makes 4 steps work.** Running a slow model at 4 steps without distillation loses placement and quality in both pairs.
3. **Timing matters.** Box information arriving mid-generation has much less effect, even on the slow model.
4. **For the main project:** the 66% → 17% drop of training-free guidance is therefore **specific to guidance**, which has to act inside steps the student skips. It is not a general loss of box control under distillation.

**Limits:**
- two model pairs;
- one noise seed;
- one detector (RT-DETR, at 512²; FLUX images were downscaled from 1024²);
- the GLIGEN fast model uses LCM-LoRA, a lighter distillation than the main project’s TDM;
- dev and schnell are different distillations of the same base, and which one the InstanceAssemble adapter was trained on is unverified;
- the timing test is about box conditioning, so its link to guidance is an analogy, not a direct test.

## Why guidance still matters (vs box conditioning)

Box conditioning gives the best placement and survives distillation. So why work on guidance?

Guidance's main practical value is that it **works on a model as it is, with any goal you can score, and without training anything.** Use cases:

1. **When no trained adapter exists for your model.** New base models come out constantly (SD → SDXL → SD3 → FLUX → …). Box-input adapters like GLIGEN or InstanceAssemble have to be trained separately for each base model, on large box-labelled datasets. Guidance works on a new model on day one.
2. **When the goal isn't a box.** Any objective you can turn into a differentiable score can steer generation, and objectives can be combined at generation time:
   - layout: boxes, masks, multiple objects (BoxDiff, Layout-Guidance);
   - making sure every object appears and attributes stay correct (Attend-and-Excite);
   - reward or preference scores: aesthetics, CLIP match, human-preference models;
   - identity or style matching to a reference image;
   - image restoration: inpainting, super-resolution, deblurring (diffusion posterior sampling);
   - safety: steering away from unwanted content.

   Training an adapter for every such goal, and every combination of goals, isn't realistic.
3. **Per-image, adjustable control.** You can choose the strength, the target and the steps for each image, with no extra weights to store or load.
4. **Domains with little labelled data.** Medical images, video, 3D and scientific data rarely have box-annotated training sets, but you can often write a loss.

**Trade-offs, for balance:**
- Guidance is slower, since it needs a gradient at several steps.
- It is usually less precise than a well-trained adapter on that adapter's specific task (GLIGEN 90% vs the PixArt guided teacher's 66%).
- It breaks on fast distilled models.

That last point is the gap this study isolates. Box *conditioning* stays fine after distillation; training-free *guidance*, which needs no training and works for any objective, does not. Restoring guidance on fast models is what the main project's response network aims at.

## Files

- **Spec:** `spec.md` (registered before each run; addenda A and B).
- **Literature:** `literature-report.md`, `research-notes/`.
- **Reports:** `final-report/gligen-report.json`, `final-report/flux-report.json`.
- **Code:** `src/guidance_benchmark/studies/box_conditioned/`; tests: `tests/studies/test_box_conditioned.py`.
- **Images and per-image scores:** `results/STUDY1-box-conditioned-distilled-pairs/` (git-ignored).
- **Run log:** `UPDATES.md`.
