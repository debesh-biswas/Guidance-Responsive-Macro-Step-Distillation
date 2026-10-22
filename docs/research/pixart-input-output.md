# PixArt input/output explainer

The active teacher is the original frozen PixArt-α XL 512 model. This page uses
existing saved outputs only; it does not check the scheduler or evaluate a model.

Open the portable [HTML viewer](../../results/E11-explainer/pixart-explainer.html)
in a browser, or download that single file. Images and data are embedded.
A ZIP copy is at `results/E11-explainer/pixart-explainer.zip`.

The simplified page defaults to E11 with three equal-size columns and a shared
prompt. Each card states its input, intervention and output path in the same
order. The cat example and GAD reference have separate tabs. Technical seeds,
hashes, job details and source paths are collapsed. Latent previews, score
controls, the long timeline and repeated explanations have been removed.

For the first cat example, both teacher versions receive exactly **“A black cat
laying in the sun under a bench”**. The additional guided objective is to place
the cat inside the specified box; this is not a rewritten text prompt. The red
box overlay marks the same requested location on both output images.

The short GAD/ours comparison uses parallel questions about what is learned and
how it is used. No matched guided GAD-versus-E11 image comparison is available.

The optional **See each nudge** section reads all five per-step records directly
from each saved oracle JSON (E11 pair_collection.interventions or E10
interventions). It displays diffusion time, computed update RMS, attention
before/after, and whether the perturbation is an input to ours. RMS is a latent
update magnitude before precision rounding, not a pixel displacement. No
intermediate decoded RGB frames or all-five spatial update arrays were saved;
the table does not imply a visual trajectory or per-step learned predictions.

## Correct labels

- **Input:** a text prompt and a random latent, not an MNIST digit or source photo.
  Our spatial-control task additionally specifies a named object and target box.
- **Unguided teacher:** no additional layout nudges. Text conditioning/CFG remains.
- **Oracle:** the teacher actually computes the five guidance interventions.
  This guided endpoint supplies the response-learning reference.
- **Learned response:** the compact model predicts the cumulative window response
  from true x674 and only the first applied perturbation. Its correction is added
  to unguided x449, followed by ordinary teacher continuation.

The teacher still uses twenty sampling evaluations. Five nudges happen at
674/629/584/539/494; the first is a retained boundary and the remaining four are
inside the interval. The latest submitted job is E11 development8213632,
preregistered in044464d and repaired ind5df58f. Its protocol builds paired data,
trains a compact response network with three seeds and compares unguided,
identity, fitted scalar, learned and guided oracle. This is an oracle-state
feasibility study; a complete accelerated student has not been established.
See [E11 spec](../../experiments/E11-pixart-window-response/spec.md).

## What is displayed

The viewer uses the first three records, without success/quality filtering:

1. E10 selection rows0–2, seed5161: identical prompt/noise for unguided and
   selected five-nudge teacher. Box overlays are display annotations.
2. E11 development rows0–2, seed9203: three matched columns show unguided,
   oracle and learned outputs. Identity/scalar controls remain in the source
   records but are hidden from the presentation.
3. M2 sample indices0–2: original teacher versus the authors' released GAD
   student with the same prompt and seed. Neither was given layout nudges in
   these samples. This is not the tiny smoke-trained GAD model or a new benchmark.

The initial noise arrays were not saved as input pictures. The viewer reports
recorded seeds/hashes rather than inventing noise images. It displays each
actual prompt and source path. Source images remain unchanged. Any detector
scores shown are copied from saved score JSONs, not newly evaluated, and do not
prove human-perceived image validity. Different tabs are not paired across runs.

## GAD distinction

A practical motivation is layout control for an advertisement: place the object
inside a specified region while leaving space for text. Prompt-only placement
can work; the unguided baseline still follows its caption. Current E11 keeps
that caption fixed and does not compare against rewritten spatial prompts.
It therefore cannot establish superiority over prompt engineering. Matching
such a baseline or demonstrating lower inference cost requires a separately
registered experiment; the current nudges are a control mechanism, not a proven
deployment advantage.

GAD's training objective preserves sensitivity to input perturbations, including
retained intermediate states in few-step models. Its reported layout-control
experiment manipulates initial noise. Our study instead learns the endpoint
response of a fixed feedback-guidance window. This is a different question;
matching responses alone is not a novelty claim. See the
[GAD paper](https://arxiv.org/html/2606.01651), sections4.1/5.3, and
[local research review](gad/README.md).

No GAD layout-nudge input/output pairs were saved in M2, so the viewer does not
label its ordinary generated images as a nudge experiment.

## Rebuild without any model calls

```bash
PYTHONPATH=src .venv/bin/python scripts/e8_cpu_guard.py --cores 2 \
  --module experiments.E11-pixart-window-response.make_explainer -- \
  --output results/E11-explainer/pixart-explainer.html --count 3
```

The source/template live under experiments/E11-pixart-window-response. A companion
`.manifest.json` contains input/output hashes, source commit and the selection
rule. Large self-contained HTML/image payloads remain outside Git; the committed
manifest and generator make provenance inspectable. This is documentation within
unfinished E11; no new experiment or stacked branch is started.

## Proposed prompt-only control and student stage

The optional prompt-only/box panel explicitly labels a future comparison, not
saved results. Both arms would use “A sandwich on the left, leaving room for
text.” with paired noise; only one receives the extra rectangle/nudges.
Existing E11 images do not use this caption. A formal comparison needs its own
registered specification and authorized execution.

E11 trains the response network, while the frozen teacher generates images.
The final accelerated system also needs a compatible fast student generator,
trained/adapted or reused from a suitable existing checkpoint. Decision0002
requires a confirmed response pass before a new approximate-state specification,
then transfer evidence before matched-latency evaluation. No student training
is started or automatically authorized by this explanatory page.
