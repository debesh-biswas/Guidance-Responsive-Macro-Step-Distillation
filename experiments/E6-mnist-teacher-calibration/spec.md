# E6: MNIST Teacher and Evaluation Calibration

STATUS: closed-negative

Registered before implementation or execution. User authorized the saved E5
diagnosis and MNIST transition. This unit builds the dataset, guidance and
independent evaluation classifiers, two generative teachers, and teacher-control
calibration. It does not train a response model or access a final test set.

## Hypothesis and Stage Gate

At least one compact MNIST teacher can improve target-digit control with an
internal classifier-guidance intervention while retaining independent image
quality proxies. Classifier recognition is NOT ground-truth image validity.
Calibration must precede a separately registered MNIST response experiment.

## Dataset and Frozen Splits

Download ONLY the official 60,000-image training IDX files (images and labels)
from the HTTPS PyTorch mirror. Check the upstream published MD5 digests, then
record SHA-256, source, authors and preprocessing. Reject oversized content,
wrong IDX magic/dimensions/counts or corrupt bytes. Never download, read or
decode `t10k-*`; neither disk test archive is used. No torchvision dependency
is needed because its dataset downloader also fetches the final test files.

Use `np.random.default_rng(2026).permutation(60000)`: first 50,000 training,
next 5,000 development, last 5,000 held-out real confirmation images. Preserve
original indices as IDs and verify disjoint exhaustive splits. Pad 28x28 to
32x32 with two black pixels per side; teacher data are scaled to [-1,1],
classifier/quality inputs to [0,1]. No augmentation or disk thresholds.
Persist train/development/confirmation as separate checked archives. During
model training and selection, the confirmation archive is never opened; only
its expected hash and split IDs are carried in provenance.

Guidance classifier trains on the first 25,000 training indices; evaluation
classifier trains on the remaining 25,000. Teachers train on all 50,000.
Select checkpoints and calibrate thresholds using development only. Access
real confirmation indices only after classifier, teacher and guidance selection
are frozen. The official 10,000-image test set remains untouched.

## Models and Fixed Training

Guidance and evaluator: distinct CNN weights/architecture widths (32 and 48),
two convolution/ReLU/pooling stages, hidden linear 128, ten-class logits.
Guidance uses max pooling, evaluator average pooling. Adam lr 0.001,
batch 128, ten epochs, seeds 211/223. Select highest development accuracy,
then lowest cross-entropy, then earliest epoch. Each must reach development
accuracy >=0.98 or stop before generated-image selection/confirmation.

Train two unconditional 32-channel `VelocityUNet` teachers from scratch:
- rectified flow, MSE on velocity of the linear noise-to-image path;
- DDPM, epsilon MSE, 1,000 linearly spaced betas from 0.0001 to 0.02.

Each uses Adam lr 0.001, batch 128, twenty epochs, initialization seed 301,
batch-order seed 313, noise seeds 307 (flow) / 311 (DDPM), EMA decay 0.999.
Evaluate EMA on fixed development noise seed 401 every epoch; select lowest
own-family validation loss, ties earlier. Losses across families are not
comparable. Record all histories, chosen epochs, work and runtime. Equal epochs
and architecture do not imply equal wall-clock cost.

RF sampling: fifty midpoint-Euler steps. DDPM sampling: deterministic DDIM
(eta=0), fifty rounded evenly spaced noise indices from 999 down to 0, final
alpha=1. Predict raw x0 without clipping; clamp only for classifier and quality
evaluation. Both samplers expose progress from noise (0) to image (1), and
identical CPU-generated initial noise for a paired generation seed.

## Guidance, Quality and Diversity

Guide with cross-entropy of ONLY the guidance classifier on the clamped clean
estimate: RF `x+(1-t)*v(x,t)`; DDPM `(x-sqrt(1-alpha)*epsilon)/sqrt(alpha)`.
After an interior sampling boundary at progress tau, subtract the gradient
normalized to per-image RMS, times strength. A zero gradient produces zero
change. Single intervention; do not transplant E4 window or its strengths.
For DDIM use the next noise index's clean estimate before subsequent update.

Fixed development grid: tau {0.3,0.5,0.7}, RMS strength
{0.005,0.02,0.05,0.1}. Also unguided. Balanced digit targets (index mod 10,
then deterministic permutation seed 1201), 500 targets, paired noise seeds
131/137/139. Separate selection within each teacher family.

Evaluation classifier is frozen, never used in guidance gradients. Confidence
threshold: fifth percentile of maximum softmax confidence among correctly
classified development real images. This is a development-calibrated
recognition proxy; it is not a digit-realism guarantee.

Independent quality proxy: fixed grayscale 2x2-average-pooled pixels (16x16
features), nearest-neighbor manifold membership using k=3 reference radii.
Reference bank: first 200 examples of each class from training order (2,000).
Radius is distance to the third OTHER reference neighbor. Generated precision
proxy: membership in at least one reference ball. Recall proxy: fraction of
held-out real development/confirmation features inside at least one generated
k=3 ball. Use first 200 examples per class from the corresponding real split
as the recall bank. These pixel-space proxies are inspired by precision/recall
manifolds but are not Inception FID or human perceptual validity.

`quality_proxy_rate`: independent evaluator confidence above frozen threshold
AND pixel-manifold membership. `CSR_proxy`: requested class recognized by the
independent evaluator AND quality proxy. Also report plain target-class rate,
guidance/evaluator disagreement, precision/recall proxies, generated class
histogram and minimum class fraction for unguided coverage, within-target
pixel variance, raw out-of-range fraction and runtime/work. Invalid/proxy-rejected
outputs remain in denominators. Save fixed first-six-per-arm sample grids and
raw arrays; grids do not silently select good samples.

## Selection and Fresh Confirmation

Teacher family is eligible only if unguided mean quality_proxy_rate >=0.80
and every evaluator-predicted class has mean fraction >=0.01. Candidate guidance
is eligible if mean CSR_proxy exceeds unguided by >=0.10 and mean quality
is >=0.80 and within 0.02 of unguided. Select highest CSR_proxy, then quality,
smaller strength, earlier tau. Freeze selected IDs, classifier thresholds and
all checkpoint/input hashes before accessing any confirmation indices.

If no candidate is eligible in either family, stop with a negative calibration
outcome. No generated confirmation targets or sampling units are created, and
the prepared real confirmation archive is not opened. Otherwise confirm only the
selected candidate(s) plus matching unguided controls. Use 1,000 fresh balanced
targets permuted with seed 1202, noise seeds 149/151/157; hold-out real recall
bank comes only from the real confirmation split. No choices may change.

Each family passes if all three guidance-quality conditions above hold on
confirmation and its unguided teacher still passes quality/coverage. Report
all confirmed arms, per seed, mean/population std; CSR proxy Wilson 95%
intervals per seed. Among passing families choose highest CSR_proxy, then
quality, then fewer measured sampling seconds, then lexicographic family name.
This selection is a frozen handoff for a later response specification, not
evidence that one family is inherently superior. Fixed thresholds are prospective
engineering bars. A failed run cannot extend epochs/grid under this spec.

## Recovery, Provenance and Budget

One SCC GPU >=16 GB, eight cores, 32 GB host RAM, four-hour ceiling; provisional
20--90 minutes after scheduling. User's `ok do all` authorizes this bounded
MNIST stage. No automatic response-training or follow-on submission. Save
atomic model/optimizer/EMA/RNG/loader checkpoints every epoch and every completed
sampling/evaluation arm-seed unit. Resume validates source/spec/configuration,
dataset/checkpoint hashes and completed output integrity; reject execution
changes, permit documentation-only commit changes with new attempt provenance.
Email begin/end/abort to configured address; job script/log records actuals.

Run artifacts live in ignored `data/mnist/`, `results/E6-mnist-teacher-calibration/`,
`reports/` and `artifacts/`. Record source checksums, indices, config, seeds,
software, loaded environment, hardware, scheduler job/resources, clean Git,
UTC times, complete histories, thresholds, decisions and negative results.
Small summaries only in git. Heavy training/sampling/evaluation SCC only.

Tests before submission: train-only downloader and IDX bounds/checksums,
split exhaustiveness/disjointness, padding/scales, model shapes, deterministic
resume and input/source/hash rejection, RF/DDIM equations and zero-guidance
equivalence, independent evaluator never used for guidance, kNN self exclusion
and fixed reference membership/recall, threshold calibration, strict selection
and inclusive gates, no-eligible confirmation isolation, full tiny synthetic
end-to-end including save/resume, compile, shell syntax, full supported suite.

## Sources and Licensing

- Dataset: LeCun, Cortes and Burges, MNIST. Official publisher page:
  https://yann.lecun.org/exdb/mnist/ ; official ecosystem checksums/mirror:
  https://docs.pytorch.org/vision/main/_modules/torchvision/datasets/mnist.html .
  Publisher page does not clearly specify a dataset license; record this
  uncertainty in the manifest. Do not infer dataset licensing from a mirror's
  software license or redistribute raw data in git.
- RF: Liu, Gong and Liu, *Flow Straight and Fast*, ICLR 2023,
  https://arxiv.org/abs/2209.03003 .
- DDPM: Ho, Jain and Abbeel, NeurIPS 2020,
  https://arxiv.org/abs/2006.11239 . DDIM: Song, Meng and Ermon, ICLR 2021,
  https://arxiv.org/abs/2010.02502 . Models are trained from scratch using
  repository implementations; no externally licensed weights downloaded.
- Quality motivation: Kynkaanniemi et al., NeurIPS 2019,
  https://papers.nips.cc/paper_files/paper/2019/hash/0234c510bc6d908b28c70ff313743079-Abstract.html .
- Classifier-confidence limitation: Nguyen, Yosinski and Clune, CVPR 2015,
  https://openaccess.thecvf.com/content_cvpr_2015/html/Nguyen_Deep_Neural_Networks_2015_CVPR_paper.html .
