# E55: background-copy schedule for the run-B student (how many copies before the image can blend)

Branch `E55-copy-schedule-check`, from `main` (`b40e055`).

User, about the background-kept rows: "If we add so many copy backgrounds, maybe the steps can't blend … Do you think so many copy steps is necessary?" Then: "Yes, run the copy schedule check, then we'll redraw level 7."

## Question

The run-B background-kept student copies the plain student's background back before steps 2, 3 **and 4** (`combo_full_n2_e030_p075_rboth_a224`, E48). Its border colour jump is 15.4, against 4.5 without the copy (A29). Does leaving the last step (or the last two steps) free to blend remove the seam, and what does that cost in objects placed and background kept?

## Methods (fixed now)

The same run-B full method as E48: 2 half nudges at 899, step 1, edit region, learned push (×0.75), 2 half region-only nudges before steps 2 and 3. Background copied from the plain student (same noise) outside the region:

| Method | Copies before step | Steps left to blend after the last copy |
|---|---|---|
| `combo_full_n2_e030_p075_rboth_a224` (E48, stored) | 2, 3, 4 | none (only the last step itself) |
| `combo_full_n2_e030_p075_rboth` | 2, 3 | step 4 |
| `combo_full_n2_e030_p075_rboth_c449` | 3 | step 4 (step 2 also runs without a copy) |

`rboth` is the existing E35/E38 configuration, unchanged. `rboth_c449` skips the copy before step 2; the plain path still advances, so the copy before step 3 uses the plain state at the right noise level.

## Rows and measures

- E38 test rows: 4 shards × 256, 3 replicate noises (same as every main-table row); paired with the E38 teacher store.
- Per method (descriptive; the user picks the level-7 schedule from these numbers):
  - objects in box, prompt match, realism gap, seconds: `push-aggregate --unit e55` (decide41 per method);
  - pooled realism gap: `kid_pooled --methods …`;
  - background kept vs the plain student: `bg_paired --extra-store E55-copy-schedule-check --extra-method m --extra-own tdm_plain`;
  - border colour jump and edge ratio: `seams --e55`, using the method's own A29 region (the region is marked before any copy, so it equals the run-B method's).
- Reference rows read from storage: the E48 background-kept student (copies before 2, 3, 4) and the run-B method without copies.

## Compute

12 jobs (`e55-K`, shards 0–3 × replicates 0–2), 1 L40S each, h_rt 2 h, mail on begin, end and abort. About 15–25 min per job; about 3 GPU-hours in total. CPU summaries follow.
