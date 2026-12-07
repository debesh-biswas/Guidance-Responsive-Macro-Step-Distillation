# E56: ablation ladder, run-B rows (push after student step 1)

Branch `E56-ablation-ladder` (registers E56, E57 and E58 together; one ladder, three job sets), from `main` (`ed0a7d2`).

User: "Queue runs for everything that is missing." The ladder (levels 0–7) and its rows were agreed slide by slide in the ablation deck ("Ablation plan: learned push vs self-guidance"); this unit runs every run-B row that has no test-set result yet. The grid is descriptive: no row is selected and there is no go/no-go rule.

## Rows (fixed now)

Same frozen TDM student, E31 run-B push network (`big_all_s{replicate}`, ×0.75, kept inside the edit region), E38 test rows (4 × 256, 3 replicate noises). G = after step 1. Half nudge = 2 × 0.03, full = 2 × 0.06; "region" = kept inside the edit region.

| Row | Recipe |
|---|---|
| 2b | step 1, 2 full whole-image nudges, steps 2–4 (no push) |
| 3a / 3b / 3c | push + 2 half region / 2 half whole / 2 full region nudges at G |
| 4b / 4c | 3b / 3c + the same nudges again before step 3 |
| 5a / 5b / 5c | 2 half (5c: full) whole-image nudges before step 1 + 3a / 3b / 3c |
| 7 · self | standard self-guidance (2 full nudges before steps 1–3) with the edit region marked after step 1 and one background copy before step 3 |
| 7 · 2a, 2b, 3a, 3c, 4a, 4c, 5a, 5c | the matching row with one background copy, before step 3 |

Implementation: each row is the existing combination generator (`_run_combo`) with nudge sets dropped (`skip`) and the copy schedule (`copy_at`, E55); `pusheval.E56_ROWS`. Already run and not repeated: 2a (E50), 4a (E48 "no early nudges"), 6 (the method), 7·6 (E55).

## Measures

As E54/E55: `push-aggregate --unit e56` (objects in box, prompt match, per-shard realism, seconds), pooled realism (`kid_pooled --methods`), background kept vs the plain student (`bg_paired --extra-own tdm_plain`), border seams with each row's own region (saved by the same job as `regions56.npz`; `seams --store … --regions regions56.npz --only …`).

## Compute

12 jobs (`e56-K`), 1 L40S, h_rt 4 h, mail on begin/end/abort. About 4 min per row per job → about 80–90 min per job, about 17 GPU-hours.
