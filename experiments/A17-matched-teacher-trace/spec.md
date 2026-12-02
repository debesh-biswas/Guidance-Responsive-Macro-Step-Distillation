# A17: add the matched (early-unfenced) teacher to the generation traces

Branch `A17-matched-teacher-trace`, from `main` 585ca22 (A16 merged). User: "in animation add the unfenced teacher run". Visualisation only; no claim.

The E41 matched teacher (`PushEvalBackend.run_teacher_matched`) is traced on the A16 rows and noise, with a frame after each nudge (and its change map), the edit region when it is drawn at 674, and every step:
- 899: 2 nudges at 0.03, whole image;
- window 0 (899–719): one nudge per step at 0.045, whole image;
- 674 and 449: 2 nudges each at 0.03, each nudge fenced to M from the teacher's attention at 674.

All A16 methods are traced again in the same job. The fidelity check must pass for every trace: the final image equals the project generator's image (for the matched teacher, `run_teacher_matched`). Resources: 1 job, about 5 min.
