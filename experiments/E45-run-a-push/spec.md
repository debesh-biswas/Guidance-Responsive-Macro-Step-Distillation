# E45: learned push trained on the results-table teacher's guidance (run A)

Branch `E45-run-a-push`, from `main` cc684c5. This unit covers data and training (stages 1–3). The test-set evaluation (stage 4) gets its own spec section before it runs.

## Why

User (2026-12-02): there should be one teacher whose guidance works, the student should be built from it, and they should be compared, "otherwise it's not comparable".

- **The table's guided teacher is run A:** arm `window-1-0.30`, one whole-image nudge before each of teacher steps 6–10 (noise 674, 629, 584, 539, 494; η 0.06 each). It is the best E10 setting that passes every quality gate.
- **The current learned push** (E31 `big_all`) is trained on window 0 (steps 1–5, η 0.06). That setting fails E10's CLIP and KID gates as a standalone teacher.

E45 trains a push network on run A's guidance.

## Target (fixed now)

Per example, start from the plain student's state after its step 1 (noise level 674, no nudges and no push before it). The frozen teacher (classifier-free guidance 4.5) then runs teacher steps 6–10 twice from that same state:
- **unguided;**
- **guided** with run A's nudges (`advance(..., WINDOW1, eta=0.06)`).

The target d = guided − unguided, at noise level 449 (`PushDataBackend.example449` with a zero first push; `teacher_pair(row, x674, WINDOW1)`).

Starting the teacher from the student's own step-1 image, rather than from the teacher's own step-6 image, keeps the target aligned with the state the student will be in when the push is used.

## Network inputs (fixed now; `pushnet.SECOND`)

All are computed after student step 2 (674 → 449, plain):
- the student state x449 and its clean estimate;
- the student's own box-energy gradient at 449;
- the object attention at 449;
- the box mask;
- the edit region M from that attention (`anchored.edit_region`);
- the prompt's T5 tokens and object-token embedding.

The output is a direction (32 × 32) and a log size, as in E31.

## Data (fixed now)

- **Prompts:** the E31 pool of 12,288 eligible COCO train2017 prompts (same rule and order; no val2017 image). Noise `noise_seed('m3_train', 0, row)`; the real box plus the M3 alternative box.
- **Noises: 1 per prompt.** This halves the cost against E31's 2 noises (budget). About 24.5k examples. The "other noise" fit reference is therefore not available.
- **Shards:** 12, with prompt i in shard i mod 12, run with student replicate (i mod 6) mod 3 (the E31 rule). Output goes to `results/E45-run-a-push/data/shard-K`.
- **Held-out prompts:** indices 3687–4095 (the E31 `heldout_range`), used only for epoch selection and the fit check.

## Training (fixed now)

- **Models:** `big` width (49.1 M), all data, variant `both`, seeds 0, 1, 2.
- **Optimiser:** E31 settings (AdamW lr 3e-4, wd 1e-4, batch 32, ≤ 60 epochs, patience 8 on held-out loss).
- **Fit check reported:** held-out cosine, explained energy and size ratio against the zero predictor and the fitted scalar × student nudge (`pushnet.fit_check`).

**Continue rule for stage 4:** seed-mean held-out cosine > the scalar-nudge reference's. Otherwise stop and report.

## Resources

1. **Data:** 12 jobs, 1× L40S, 8 slots, h_rt 24:00:00, email bea. Measured E31 cost is about 1 s per example, so about 7 GPU-h in total (about 35 min per job).
2. **Training:** 3 jobs, 8 slots (64 GB; the data is half of E31's 93 GB peak), about 40 min each, about 2 GPU-h.

**Total:** about 9 GPU-h.
