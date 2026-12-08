# E60: learned-push students for the shifted teacher windows (B, C, D, E)

Branch `E60-shifted-window-students`, from `main` `028ac45` (E59 merged).

User (2026-12-07): after the remaining old run-A jobs finish, queue the new windows; build the data once; train the network for B, C, D and E; evaluate the learned push; prioritise D, then E, then C, then B.

## Naming (user, 2026-12-07)

Windows of the 20-step teacher, one 0.06 box-energy nudge before each step:

| Window | Teacher steps | Old name |
|---|---|---|
| A | 1–5 | run B |
| B | 2–6 | – |
| C | 3–7 | – |
| D | 4–8 | – |
| E | 5–9 | – |
| F | 6–10 | run A |

A and F already have students, so E60 covers B–E only.

## Targets: one shared data build (fixed now)

Windows B–E all end inside student step 2 (674 → 449), so each push is applied at 449, after two plain student steps, as the old run-A student (F) does. They also all start before the student's 674 state. So the teacher starts from the noise, as for the old run-B targets.

Per example (`PushDataBackend.example60`):
- **one unguided teacher path:** steps 1–10, from the noise to 449; every intermediate state is kept;
- **each window branches** from that path at its first step: it nudges (0.06) before each of its 5 steps, then continues unguided to 449;
- **target** `d_W` = guided − unguided at 449, for W = B, C, D, E, all stored in the same prompt file;
- **network inputs:** exactly E45's, at 449 after two plain student steps: state, clean estimate, student nudge, attention, box, edit region, T5 text.

Cost per example: 10 unguided teacher steps + 30 guided-branch steps + 20 nudge gradients, against 4 × 20 steps for separate builds.

**Prompts, noise and shards:** E45 rules. 12,288 train2017 prompts, 1 noise, real + alternative box, 12 shards (prompt i in shard i mod 12, student replicate (i mod 6) mod 3). Held-out prompts 3687–4095. Output in `results/E60-shifted-window-students/data/shard-K`.

## Training (fixed now)

Per window: `big` width, all data, variant `both`, seeds 0, 1, 2, with E45's optimiser and epoch selection (held-out loss only). Run with `pushnet --unit e60 --window W`, written to `models/W/big_all_sK`.

**Continue rule:** as E45, seed-mean held-out cosine > the scalar-nudge reference. A window whose network fails is not evaluated: the evaluation refuses to load it.

## Evaluation (fixed now)

E38 test rows: 1,024 prompts × 3 replicates, 4 shards, as E46. Each replicate uses its own seed's network.

Per window W, in the same jobs:
- `winW_runa_push_p075`: learned push ×0.75 at 449 + 2 fenced half nudges, the old run-A student recipe;
- `winW_runa_push_p075_nolate`: learned push only;
- `teacher_box_s{a}_{a+4}`: that window's teacher on the same rows.

**Measures:** objects in box, CLIP ratio, KID excess, masked KID; background kept and seams afterwards on CPU.

These rows are compared with the stored old run-A (F) and run-B (A) rows on the same test set. This unit is descriptive: no window is declared best on test results alone. Any later choice of a main window uses the E59 tuning rule (window D passed), not these numbers.

## Order and compute

Data holds on the remaining old run-A ladder jobs (E57). Training for each window holds on all data. Each window's evaluation holds on its own training. Submission order D, E, C, B.

Each job: 1 L40S, 8 slots, h_rt 24 h, mail bea. Estimates (from E45 and E46 timings):

| Stage | Jobs | Estimate |
|---|---|---|
| Data | 12 | ~2.5–3 h each, ≈ 32 GPU-h |
| Training | 12 | ~25 min each, ≈ 5 GPU-h |
| Evaluation | 48 | ~20–25 min each, ≈ 18 GPU-h |

**Total ≈ 55 GPU-h.** Data is resumable: a shard that stops early is resubmitted and skips finished prompts.
