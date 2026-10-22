# Guidance-Responsive Distillation: Project Stages

Repository tracks: shared `core/`, reference `disk/`, and closed-negative `legacy/mnist/`. [Decision0001](docs/decisions/0001-close-mnist-track.md) records the MNIST closure. PixArt infrastructure [M2 is complete](experiments/M2-pixart-gad-setup/summary.md); [E10 layout headroom](experiments/E10-pixart-layout-headroom/confirmation-summary.md) reports full_guidance_only after held-out confirmation. Its registered next step is a guidance/novelty decision review before response work. Historical reruns require the tags in [docs/REPRODUCING.md](docs/REPRODUCING.md); this layout change does not revise scientific stage gates.

This is the rough order of work. Use Plan mode later to turn each stage into a detailed plan. The original concept is in [Writeup.md](Writeup.md).

## 1. Set the scope and check related work

**Status: complete.** The publication-first assessment is recorded in [docs/RESEARCH_BRIEF.md](docs/RESEARCH_BRIEF.md). It compares response-preserving distillation and few-step guidance methods and narrows the question to a single intervention inside a skipped sampling interval.

## 2. Build a small, controlled experiment

**Status: complete.** The initial benchmark uses positioned disks, deterministic training/validation/test splits, differentiable centroid guidance, and an independent geometry evaluator. Runtime measurement is specified for Stage 3, when models exist to measure.

## 3. Establish the teacher and basic baselines

**Status: complete.** The 20-epoch MPS teacher produced 98.4% valid disks, full 5×5 supported-grid coverage, and a mean disk IoU of 0.978. Across three disjoint validation runs of 128 targets, the oracle intervention raised mean CSR from 3.1% to 5.7% and reduced mean valid-image position error from 0.273 to 0.221, with validity changing from 96.6% to 94.5%. A fitted scalar response retained 91.9% validity but reached only 3.4% CSR; direct identity correction reduced validity to 81.0%. The oracle effect is repeatable but variable, and simple endpoint corrections do not reproduce it.

## 4. Test the idea with the true intermediate state

**Disks: complete via [E5](experiments/E5-window-response/summary.md).** The
registered response-MSE/CSR/relative-validity gate passed for a fixed hidden
window. Absolute validity remains weak; this is mechanism evidence, not a
practical inference-speedup claim. Earlier E1/E2 negative gates remain unchanged.

**Real images: PixArt track, spec pending.** MNIST's prerequisite teacher/guidance
handoff closed-negative before a response model could be trained. M2 setup and
pipeline smoke are complete; test teacher layout-control headroom next, then register the real-image
oracle-state response comparison. State approximation remains a later stage.

Give the response model the teacher's actual intermediate state and guidance. Test whether learning the intervention's effect beats no correction and simple identity or scalar corrections. This isolates the core mechanism before introducing approximation errors.

**Checkpoint:** If the learned response does not help under these favorable conditions, revisit the hypothesis before scaling.

## 5. Make the method work without skipped teacher steps

Replace the true intermediate state and its clean-image estimate with inexpensive approximations available at inference. Train under these practical conditions and measure how much performance is lost relative to the previous stage.

**Checkpoint:** If the advantage disappears, investigate state and guidance estimation before adding complexity.

## 6. Compare complete methods at matched runtime

Include all inference costs. Compare against ordinary guided distillation, a relevant sensitivity-matching baseline, and a baseline allowed extra sampling steps within the same runtime budget.

**Checkpoint:** Continue only if the method offers a useful control–runtime tradeoff without materially degrading quality or diversity, or if the failure reveals a clear research finding worth studying.

## 7. Check robustness and generalization

Use validation experiments to test new target positions, intervention times, and guidance strengths. Repeat runs to assess reliability. Identify where the method works and where it fails; keep the final test set untouched during development.

## 8. Scale according to the observed bottleneck

Increase epochs only while validation performance benefits. Add training data if generalization is limited, and increase model capacity only when evidence supports it. Move to more complex images once the small experiment supports the mechanism.

## 9. Try broader constraints if time and evidence justify it

Evaluate transfer to a held-out constraint family. Consider multiple interventions or larger image models as extensions, rather than requirements for the first result.

## 10. Freeze the method, evaluate, and write up

Fix model choices, thresholds, and evaluation procedures before final testing. Report control, runtime, quality, diversity, uncertainty, and failure cases. State whether the original hypothesis was supported and what remains unresolved.

## What counts as progress

Lower training loss alone is not enough. The main target is better constraint satisfaction at comparable end-to-end runtime while retaining image quality and diversity. A well-supported negative result can also establish which assumption failed.

E10 closure: [decision 0002](docs/decisions/0002-pixart-window-response.md) completes the required review. A separately registered fixed-window oracle-response feasibility study may follow; E10 remains full_guidance_only. Approximation and matched-latency claims remain conditional.

[E11 fixed-window response feasibility](experiments/E11-pixart-window-response/README.md) is preregistered, implemented and verified offline; ready for user-side SCC development submission. Initial job8196734 saved teacher pairs but failed sampler consistency before response training. The frozen-loop repair awaits GPU validation/retry; no confirmed response result exists, and approximation/speedup stages remain gated.
