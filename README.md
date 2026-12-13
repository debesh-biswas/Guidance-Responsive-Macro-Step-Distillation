# Learning to Push: Carrying Training-Free Layout Guidance into Few-Step Diffusion Students

**Debesh Biswas** · Boston University

[![Status: to be submitted to ICCV 2027](https://img.shields.io/badge/status-to%20be%20submitted%20(ICCV%202027)-orange)](Learning_to_Push.pdf)
[![Paper PDF](https://img.shields.io/badge/paper-PDF-blue)](Learning_to_Push.pdf)
[![License: all rights reserved](https://img.shields.io/badge/license-all%20rights%20reserved-lightgrey)](LICENSE)
[![Python 3.10–3.13](https://img.shields.io/badge/python-3.10--3.13-informational)](requirements.txt)

> **Status: to be submitted to ICCV 2027.** This is a manuscript, not a peer-reviewed or published paper. Copyright © 2026 Debesh Biswas, all rights reserved: no part of this repository (code, paper, figures or data) may be copied, reused, modified or redistributed without written permission. See [LICENSE](LICENSE).

📄 **[Paper (PDF, manuscript)](Learning_to_Push.pdf)** · 🧪 [Experiment index](experiments/README.md) · 📚 [Documentation](docs/README.md) · 📝 [Paper source](paper/iccv2027/)

![Teaser: box control for a 4-step student](docs/assets/teaser.png)

*The fire hydrant should be inside the red box. Without guidance both models draw it elsewhere; the guided 20-step teacher fills the box but loses most of the scene; student self-guidance stretches the object; the learned push alone leaves a second hydrant; ours places one hydrant and keeps the scene. Same test noise for all.*

## Summary

Training-free layout guidance places an object inside a user-given box by repeatedly nudging the noisy latent so that the object word's cross-attention moves into the box. It needs many sampling steps, and few-step distilled students leave almost none: guiding a 4-step student directly (*student self-guidance*) moves objects but redraws most of the scene. We learn what the guidance would have done instead of running it. A small network, trained offline on a 20-step PixArt-α teacher, predicts how the teacher's guidance over a window of its steps changes the latent, and the 4-step student applies this **learned push** once, at a *guidance point*. A few of the student's own nudges complete the move, and the background outside the object's region is copied back from the unguided student. The paper also slides the teacher's guidance window across six positions (A–F) and ablates every part.

## Results (test set)

<!-- results:start -->
| Method | Objects in box (%) ↑ | Prompt match ↑ | Realism gap (×10⁻³) ↓ | Background kept ↑ |
|---|---|---|---|---|
| Teacher (20 steps), box guidance, window A | 67.1 | 0.905 | 12.3 | 0.33 |
| Teacher (20 steps), box guidance, window D | 72.0 | 0.966 | 3.8 | 0.42 |
| Teacher (20 steps), box guidance, window F | 66.0 | 0.983 | 1.8 | 0.51 |
| Student (4 steps), self-guidance | 62.8 | 0.978 | 3.3 | 0.29 |
| Student (4 steps), self-guidance + background copied back | 61.1 | 0.989 | 3.6 | 0.57 |
| **Ours**, window A | 76.8 | 0.982 | 4.1 | 0.54 |
| **Ours**, window D (main) | 66.0 | 0.986 | 4.8 | 0.72 |
| **Ours**, window F | 62.6 | 0.991 | 4.2 | 0.73 |

Ours = learned push + the student's own nudges + background copied back. 1,024 COCO val2017 prompts × 3 seeds. Paired gain of ours over student self-guidance in objects in box (same prompts and noise, 95% interval): window A +14.0 [12.1, 15.9], window D +3.3 [1.3, 5.3], window F -0.2 [-2.2, 1.8]. Generated from `paper/iccv2027/tables/numbers.tex` by `scripts/release/build_release_docs.py`; full tables, intervals and seams are in the paper.
<!-- results:end -->

## Repository map

| Path | What it contains |
|---|---|
| [`Learning_to_Push.pdf`](Learning_to_Push.pdf) | The paper manuscript (main text, references and appendix). |
| [`paper/iccv2027/`](paper/iccv2027/) | Paper source; `tables/` and most `figures/` are **generated** by [`scripts/`](paper/iccv2027/scripts/) from stored results. |
| [`src/guidance_benchmark/pixart/response_unet/`](src/guidance_benchmark/pixart/response_unet/) | The method: push network (`pushnet.py`), training data (`pushdata.py`), generation and evaluation of every method (`pusheval.py`), job entry point (`run.py`), generation traces (`trace.py`). |
| [`src/guidance_benchmark/pixart/`](src/guidance_benchmark/pixart/) | PixArt-α teacher and student, box guidance (`layout/`), measures: realism (`kid_pooled.py`), background kept (`bg_paired.py`), seams (`seams.py`). |
| [`experiments/`](experiments/README.md) | One folder per experiment or analysis unit, each with its registered `spec.md`; [index](experiments/README.md) marks the units the paper uses. |
| [`UPDATES.md`](UPDATES.md), [`JOB_LOG.md`](JOB_LOG.md) | Dated log of every decision and result; every cluster job with its outcome. |
| [`docs/`](docs/README.md) | Proposal, research plan, reproduction guide, provenance, decision records. |
| [`tests/`](tests/) | Offline unit tests (no GPU, no model downloads). |
| [`scripts/`](scripts/) | Cluster job scripts (`active/`), CPU guard, release-page builder (`release/`). |
| [`analysis/`](analysis/), [`studies/`](studies/), [`configs/`](configs/) | Earlier analyses (A1–A11), the box-conditioned study data rules, shared configs. |
| [`archive/`](archive/) | Superseded drafts and notes kept for the record. |

## Reproducing the paper

**Environment.** Python 3.10–3.13; `python -m venv .venv && .venv/bin/pip install -r requirements.txt`. Generation needs the PixArt-α teacher, the TDM 4-step student and an NVIDIA GPU (all runs used an L40S); see [`docs/REPRODUCING.md`](docs/REPRODUCING.md) and [`docs/PROVENANCE.md`](docs/PROVENANCE.md).

**Tables, numbers and figures from stored results** (run from the repository root; the stored images and per-image scores are large and live on cluster storage, not in git):

```bash
.venv/bin/python paper/iccv2027/scripts/make_tables.py      # every table and tables/numbers.tex (all numbers in the text)
.venv/bin/python paper/iccv2027/scripts/strip_figures.py    # generation strips and teaser (from the A31/A32 traces)
.venv/bin/python paper/iccv2027/scripts/qual_figure.py      # rule-picked qualitative cases
.venv/bin/python scripts/release/build_release_docs.py      # this README's results table, teaser image and experiment index
```

**New runs.** Every run is registered first (`experiments/<unit>/spec.md`, `config.json`, `approval.json`) and launched from a frozen checkout with [`scripts/active/run_push_scc.sh`](scripts/active/run_push_scc.sh) (`PUSH_PART=<unit>-<part>`); see a recent unit such as [`experiments/E61-window-ladders/`](experiments/E61-window-ladders/) and its entries in [`JOB_LOG.md`](JOB_LOG.md). Tests: `.venv/bin/python scripts/e8_cpu_guard.py --cores 2 --tests`.

## Project history

The repository started from a broader question, preserving a teacher's response to guidance inside skipped sampling intervals, under the working name *Guidance-Responsive Macro-Step Distillation*. Earlier tracks (a disk-placement reference mechanism, an MNIST track with a negative result, and the first PixArt-α headroom studies) are described in [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md); the learned push and its evaluation run from E19 onward ([index](experiments/README.md)).

## Citation

The paper has not been submitted or published yet; please do not cite or redistribute it without permission. If you have permission:

```bibtex
@unpublished{biswas2026learningtopush,
  title  = {Learning to Push: Carrying Training-Free Layout Guidance into Few-Step Diffusion Students},
  author = {Biswas, Debesh},
  note   = {Manuscript, to be submitted to ICCV 2027},
  year   = {2026}
}
```

## Future work

From the paper's Future Work section:

- **Two students × two kinds of guidance.** The experiments use one student (distilled with trajectory distribution matching) and one form of nudge. The next step crosses two students — the same one, and a student distilled with an added geometric-alignment term that restores its sensitivity to the initial noise (GAD) — with two forms of guidance: our learned push and the spherical Gaussian constraint, which keeps each guidance step close to the data manifold.
- **One push network for more settings.** A single push network that covers several guidance windows and several boxes per prompt.
- **Human evaluation.** A human study of placement and of how well the object is drawn, alongside the automatic measures.

## License

Copyright © 2026 Debesh Biswas. **All rights reserved.** No licence is granted; see [LICENSE](LICENSE).
