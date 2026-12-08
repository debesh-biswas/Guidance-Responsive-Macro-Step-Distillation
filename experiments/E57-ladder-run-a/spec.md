# E57: ablation ladder, run-A rows (push after student step 2)

Registered with E56 (same branch, same user request, same measures). Every run-A row without a test-set result.

E45 run-A push network (`big_all_s{replicate}`, ×0.75, inside the region). G = after step 2. `pusheval.E57_ROWS` → arguments of the generalised `run_runa_student` (its defaults reproduce E46/E47 exactly; unit-tested):

| Row | Recipe |
|---|---|
| 2b | steps 1–2, 2 full whole-image nudges, steps 3–4 (no push) |
| 3b / 3c | push + 2 half whole / 2 full region nudges at G |
| 4a / 4b / 4c | 3a / 3b / 3c + the same nudges again before step 4 |
| 5a / 5b / 5c | 2 half (5c: full) whole-image nudges before step 2 + 3a / 3b / 3c |
| 6 | 2 half whole before step 2 + 3a + 2 half region before step 4 |
| 7 · 2a, 2b, 3c, 4a, 4c, 5a, 5c, 6 | the matching row with one background copy, before step 4. With nudges before step 2 the plain path is the plain student from the same noise. |

Already run: 2a (E47 no-later), 3a (E46), 7·3a (E47). Measures as E56 (`regions57.npz`). 12 jobs (`e57-K`), h_rt 4 h, about 17 GPU-hours.
