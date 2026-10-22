# PixArt research presentation

Open `results/E11-explainer/pixart-explainer.html` locally in a browser. Everything
is embedded. `pixart-explainer.zip` contains the HTML, provenance manifest and
opening instructions. These files are generated from saved outputs; the builder
never calls a model, evaluates an image, reads protected archives or polls jobs.

The page opens as a eight-part presentation. Use Back/Next or the left/right
arrow keys; “Read all” restores the complete page. Existing colors, cards and
research narrative are preserved.

The page follows one narrative:

1. **Our method.** Learn the endpoint difference between paired unguided and
   five-nudge teacher continuations, then investigate student transfer. The
   current E11 prototype uses the true teacher state at674 and predicts the
   response over674→449 from that state and the first perturbation.
2. **GAD comparison.** GAD distills sensitivity at inputs/retained states; our
   proposed addition predicts a policy-specific endpoint response.674 is itself
   a retained boundary; four later nudges lie inside the skipped interval. This
   is not evidence for an uncomputed-state novelty claim or a speedup.
3. **Teacher/student architecture.** Separate diagrams show the frozen T5 text
   encoder, latent/time input, PixArt transformer, sampling loop and frozen VAE
   decoder. Teacher uses20 steps with CFG4.5; fresh student uses4 steps without
   inference CFG. The student retains the original transformer architecture;
   its parameter count is read from the registered E12 config. Teacher/fake-score
   networks used only during distillation are identified separately.
4. **Equal teacher comparison.** The first three development categories, in file
   order, receive neutral versus spatial captions. For sandwich the exact pair
   is “A photo of a sandwich.” and “A sandwich on the left, leaving room for
   text.” The spatial-caption and spatial-caption-plus-box panels use identical
   prompts and noise. Only the latter receives five automatic box gradients.
   These are new registered E12 qualitative controls, kept separate from the
   development metrics. Until saved outputs exist, panels explicitly say
   pending. An old image is never presented under a new caption.
5. **Placement/visual-usefulness discussion.** One slide groups the user-selected
   parking-meter, sandwich and keyboard cases with seven saved images. Exact
   prompts and target rectangles come from development records; placement PASS/
   FAIL labels come from hash-validated saved scores. Questions are discussion
   prompts, not changed evaluation rules. The slide states that per-image IoUs
   and detector boxes were not saved and that these cases are not representative.
6. **Fresh students.** Independent plain-distillation and GAD runs initialize
   from the same original pretrained PixArt checkpoint. Fresh does not mean
   random initialization. Released GAD/M2 smoke weights do not initialize these
   runs. Displayed student evaluations use the original development caption,
   not the advertisement caption. Our response-equipped integration remains
   gated. Compatible adaptation is a later generalization study.
7. **Nudge computation.** A diagram shows attention energy, its latent gradient,
   the normalized update and continued sampling at674/629/584/539/494. Exact
   constants match the frozen E10 update. Existing E11 scalar diagnostics retain
   their actual caption. When E12 saves the arrays, shared-scale RMS maps show
   the actual applied latent changes, never purported intermediate RGB frames.
8. **Planned student state.** Its first ordinary step produces its own retained
   state at674. A branch computes the first perturbation and feeds the response
   model; the correction enters the unperturbed base endpoint at449. The page
   explicitly labels this as not implemented. There is no teacher replay or
   hidden interpolation. Gradient-provider cost and student-state error remain
   later registered questions.

Completed E11 sandwich,cat/carrot-scene and keyboard rows are visible together rather than
hidden behind the example selector. The E10 cat-under-a-bench pair is also visible; additional E10 pairs show the first three
selection examples: cat under a bench,couch and cat by a refrigerator. Every
image card has a Nudge label. The cat/carrot-scene E11 target is carrot,
so its label explicitly distinguishes the pictured cat from the guided object.
Nudge labels specify: none for prompt-only generation, actual saved
gradient times and category/rectangle objective for guided outputs, or a single
predicted endpoint response for the learned model. Pending guidance is labeled
planned. No old image is moved under a new caption.

E11 completed but failed its development response rule. The viewer reads all
reported numbers from committed `experiments/E11-pixart-window-response/summary.json`.
It does not turn improved response MSE into a successful control claim.
Confirmation remains closed; independent baseline permission comes from
`docs/decisions/0003-independent-student-baselines.md`.

E12's actual job IDs/resources/dependencies and submission times are recorded in
`experiments/E12-pixart-student-baselines/queue.json`, its `jobs/` directory and
`JOB_LOG.md`. The page reports saved status at build time, not live scheduler
status. CPU presentation jobs refresh the page after teacher controls and final
aggregation. Completion email does not imply a scientific gate passed.

Rebuild from saved files only:

```bash
PYTHONPATH=src .venv-t2i/bin/python scripts/e8_cpu_guard.py --cores 2 \
 --module experiments.E11-pixart-window-response.make_explainer -- \
 --output results/E11-explainer/pixart-explainer.html --count 3
```

The fixed first examples are never filtered by quality. The generated manifest
hashes all read source units and the output HTML. No confirmed result, matched
latency gain, formal human validity or blank text-space guarantee is claimed.

Within **Existing completed evidence**, a two-path diagram explains the saved E11
learned-response cards. The teacher keeps the original prompt. At674,
the true teacher latent and first computed box perturbation enter the trained
response network, which predicts the full five-nudge policy's endpoint change.
The base teacher continues unguided to449; the predicted change is added to
that latent at449, before the teacher completes sampling and the VAE decodes.
The diagram distinguishes a predicted change from an image and keeps the first
perturbation off the base continuation. It depicts actual E11 teacher usage,
not the planned fast student. Original prompts and result labels are unchanged.
