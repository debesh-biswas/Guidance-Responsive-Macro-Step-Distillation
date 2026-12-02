# A16: step-by-step generation traces for the explainer animation (visualisation only)

Branch `A16-generation-traces`, from `main` 53a3abb. User request: an animation of how each method generates an image, showing every nudge, half-strength nudge and learned push at the moment it is applied.

This unit makes no claim and changes no result. It records what the frozen models do on three prompts, so that a page can replay it.

## Prompts and noise

Three rows from the E38 test set: image ids 541911 (polar bear), 529649 (cat) and 400554 (truck). These are three of the four rows on the deck's qualitative slide, drawn there at random. Replicate 0 noise (base seed 9203, the project noise rule), so each final frame matches the E38 images.

## Traced generations

Every intermediate picture is the decoded **clean estimate** x̂₀ at that moment, i.e. the model's current guess of the finished image.

1. **Teacher, unguided:** 20 steps (899 → 44), classifier-free guidance 4.5.
2. **Teacher with box guidance:** one nudge (η 0.06) at each of steps 899, 854, 809, 764 and 719, the guidance whose effect is the push target. A frame is recorded before and after each nudge.
3. **Student, unguided:** 4 steps.
4. **Student self-guidance:** two nudges (η 0.06) at 899, 674 and 449, whole image; a frame after each nudge.
5. **Our method** (`combo_full_n2_e030_p075_rmask`):
   - two half-strength nudges (η 0.03) at 899;
   - the student step;
   - the edit region;
   - the learned push (× 0.75, inside the region);
   - two half-strength fenced nudges at 674 and at 449;
   - the final steps.

For every nudge and the push, a **change map** is stored: the root-mean-square latent change per position, on a 32 × 32 grid. It shows which part of the image was touched. The edit region and the box are stored for overlays.

## Fidelity check (required)

Each traced generation's final latent must equal the project generator's output for the same row and noise (max absolute difference ≤ 1e-2 in fp16):
- teacher unguided: the teacher sampling path;
- student methods: `generate_push` / `run_push`.

The result of this check is recorded in the trace metadata.

## Output and resources

- **Output:** `results/A16-generation-traces/` holds per-row, per-method frames (PNG, 512 px) and `trace.json`, with labels, step, kind, change maps, region and box. A page built from these files is published privately for the user.
- **Resources:** 1 job, 1× L40S, h_rt 1 h, email bea; about 5 min.
