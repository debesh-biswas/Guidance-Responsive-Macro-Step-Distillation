# Slide outline through E7

Use [CONTENT.md](CONTENT.md) for explanations and [RESULTS.md](RESULTS.md) for
generated values. This outline does not assume a presentation length; combine
slides if the allotted time is short.

| Slide | Main message | Suggested visual/evidence | Speaker emphasis |
|---|---|---|---|
| 1. Question and objective | Can a macro-step preserve guidance applied inside its skipped interval? | Teacher/student timeline diagram | Practical matched-cost improvement is the goal, not a completed result |
| 2. Problem | An endpoint match does not explicitly preserve internal intervention response | Continuation equation from CONTENT | State and intervention timing matter |
| 3. Core method | Learn paired guided-minus-unguided endpoint response | CONTENT pipeline diagram | Oracle state first; estimation later |
| 4. Inputs and model | Compact pixel-space U-Net response; RF and DDPM/DDIM teachers | Input/output table | No VQ-VAE; diffusion is now included |
| 5. Data and evaluation | Separate control, quality and cost | Dataset samples and metrics table | Geometry on disks; proxies on MNIST |
| 6. Baselines and gates | Compare identity, scalar, learned and oracle with paired noise | Baseline table | All registered criteria must pass |
| 7. Early failures | E1/E2 improve response accuracy but miss validity retention | `e1_metrics.png`, E2 appendix | Negative results motivate diagnosis |
| 8. Teacher headroom | Longer hidden guidance window provides useful teacher control | E4 generated table | Teacher headroom is not student speedup |
| 9. E5 response evidence | Fixed-policy oracle response passes its relative gate | `e5_metrics.png` and generated table | Absolute learned validity remains weak |
| 10. MNIST transition | Independent evaluation exposes base-teacher quality limits | E6/A5 generated tables | Class success alone is insufficient |
| 11. E7 duration result | Quality improves but neither family clears the fixed floor | `e7_quality.png` | No confirmation or response run triggered |
| 12. Literature position | Hidden-time intervention and estimation are the candidate distinction | Three-work comparison in CONTENT | Novelty and matched-cost advantage remain unresolved |
| 13. Deliverables and milestones | Reproducible evidence now; gated future work | Milestone table | Experiment work is paused; CIFAR remains optional |
| 14. Discussion | What evidence would change the next decision? | Supported-claim table | Diagnosis before another teacher repair |

For a shorter proposal talk, keep slides 1–6, 9, 11–13; use the remaining
evidence and detailed source tables as backup. For a progress talk, give more
time to the experimental sequence and limitations.

## Figure captions

- **Dataset samples:** first stored training disks; historical foundation asset.
- **E1 metrics:** registered aggregate mean ± standard deviation over generation
  seeds; response error and control gains do not clear validity retention.
- **E1 examples:** the saved run grid copied verbatim; its historical ordering
  follows the original manifest and is not a newly evaluated per-row grid.
- **E5 metrics:** fresh fixed-policy confirmation; passing is relative to scalar
  validity, not the teacher's absolute validity. Oracle-state computation costs
  are not removed by this result.
- **E7 quality:** exact EMA snapshots from one continuous training run per family;
  error bars cover generation seeds, not independent teacher-training runs.
  The horizontal line is the unchanged absolute-quality gate.
- **E7 example grids:** `e7_flow_epoch_*_examples.png` and
  `e7_diffusion_epoch_*_examples.png` copy all six original unguided first-six
  grids at epochs 20/50/100. Tile labels are the run's target and quality-proxy
  outcomes. They are fixed-order examples, not selected successes.

## Editorial checks before building slides

Keep E1/E2 failures visible. Label the E5 scope change. Label MNIST quality as
a proxy. Do not combine historical E6 and fresh E7 controls in one duration
curve. Distinguish achieved results from proposed approximation/cost/transfer
stages. Keep the final test split reserved. Cite the related papers beside
their descriptions, and preserve their verified venue labels.
