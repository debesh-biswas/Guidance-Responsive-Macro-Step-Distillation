# E54: teachers with the background kept (plain guidance) and the run-A matched teacher with whole-image nudges

Branch `E54-background-kept-teachers`, from `main` (`b40e055`).

User: "from an ablations perspective should we run bg kept for students and teachers for combinations without matched or fenced?" After the grid of all combinations was shown, the user chose the 5 rows marked "to be added": "yes go ahead, run them". The grid (✓ / to be added / not recommended, with reasons) is kept in the user's notes.

## Question

1. Does keeping the background (copying the unguided teacher outside the edit region) change how many objects the **plain-guided** teachers place, and their prompt match, realism gap and seams? Until now, background kept appeared only together with matched guidance, so the two effects could not be separated.
2. For run A: how does the matched teacher do when its steps 6–10 nudges act on the whole image? Run B already has this row (E41). With it, run A reads one change at a time: plain → matched → kept inside the region → background kept.

## Methods (fixed now)

All are the 20-step PixArt-α teacher, classifier-free guidance 4.5, with the same box energy and nudge as every unit.

| Method | Guidance | Edit region M | Background |
|---|---|---|---|
| `teacher_runa_box_anchor` | run-A box guidance: one 0.06 whole-image nudge before each of steps 6–10 (as the stored run-A table teacher) | unguided teacher attention at 449 (as E46) | kept |
| `teacher_runb_box_anchor` | run-B box guidance: one 0.06 whole-image nudge before each of steps 1–5 (as `teacher_runb_box`) | unguided teacher attention at 674 (as E42/E43) | kept |
| `teacher_dsg_w1_g010_anchor` | spherical Gaussian constraint, steps 6–10, rate 0.10 (as E51) | attention at 449 | kept |
| `teacher_dsg_w0_g005_anchor` | spherical Gaussian constraint, steps 1–5, rate 0.05 (as E51) | attention at 674 | kept |
| `teacher_runa_matched` | E46 run-A matched guidance (0.045 nudges at steps 6–10, 2 half nudges 0.03 at 449), the steps 6–10 nudges on the **whole image** | the teacher's own attention at 449; only the half nudges are kept inside it (as E41 for run B) | not kept |

**Background kept** follows the E43 rule:
- the unguided teacher from the same noise is run first; its attention gives M (the project `edit_region` rule with the box);
- after each guided-path step whose new noise level is ≥ 224, the state outside M is replaced by the unguided state at that level;
- the last steps run free, so the border can blend.

For run A nothing is guided before step 6, so the copy changes nothing before then. With the copy switched off, the code gives exactly the plain-guided teacher (unit-tested against `sample_path` and `run_teacher_sphere`).

**Region choice.** In the earlier discussion, the plan for run B was to compute the region at step 6 and copy only from step 6 on. It was changed before any run to the E43 rule: an unguided look-ahead gives the step-6 region, and the copy applies from step 1. That way, the run-B rows differ from the existing "matched, fenced, background kept" row only in the guidance.

## Rows, metrics, outputs

**Rows and pairing**
- E38 test rows: 4 shards × 256, 3 replicate noises. These are the same rows and noises as every main-table row.
- Every image is paired with the E38 teacher store, which holds the KID references.

**Per method** (descriptive; there is no go/no-go rule, because this is an ablation):
- objects in box (IoU ≥ 0.5, pooled), prompt match (CLIP ratio), realism gap and masked realism gap (per shard), seconds per image: `push-aggregate --unit e54` (decide41 per method, against the E38 method as the paired reference);
- pooled realism gap (A24 method): `kid_pooled --methods …`;
- background kept per image, as SSIM against the unguided teacher (A19/A20 method): `bg_paired --extra-store E54-background-kept-teachers --extra-method m --extra-own original`;
- border colour jump and edge ratio, against the unguided teacher, with each method's own region (saved by the same job as `regions54.npz`): `seams --e54`.

**Quality limits (reported, not used for selection):** prompt match ≥ 0.95, realism gap ≤ 6.85 ×10⁻³.

## Compute

- 12 jobs (`e54-K` for shards 0–3 × replicates 0–2).
- Each job: 1 L40S, 8 slots, h_rt 4 h, mail on begin, end and abort.
- Each job runs 5 methods × 256 rows, then the region look-ahead for the seam measure.
- Estimate: about 1–1.5 h per job, so 12–18 GPU-h in total. CPU summaries follow.
