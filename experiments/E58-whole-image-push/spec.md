# E58: learned push on the whole image (ladder row 2c, both runs)

Registered with E56. The push networks so far learn only the part of the teacher's push inside the edit region. Row 2c asks whether a push over the whole image (no region) does better or worse.

- **Training:** the E31 (run B, first stage) and E45 (run A, second stage) recipes unchanged (`big` width, all prompts, the same held-out prompts, the same stored teacher targets), except that the region is set to the whole image (`pushnet.whole_image`): target, loss and reconstruction cover every pixel, and the region input is all ones. Seeds 0–2 for each run: `whole_b_s{0,1,2}`, `whole_a_s{0,1,2}` (6 jobs). No new teacher runs. The fit check is recorded; no continue rule (the row is reported whatever the fit).
- **Generation (`ladB_2c`, `ladA_2c`):** the matching seed's network, push ×0.75 added after step 1 (run B) or step 2 (run A) with no edit region and no nudges, then the remaining plain steps.
- **Rows / measures:** E38 test rows; objects in box, prompt match, realism gap, background kept, seconds (no seams: no region). 12 jobs (`e58-K`), held on the 6 training jobs.
- **Compute:** training about 25 min per job (E45/E52), evaluation about 15 min per job; about 6 GPU-hours.
