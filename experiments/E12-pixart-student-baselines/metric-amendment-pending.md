# Approved E12 metric amendment — registered2026-10-23

User explicitly approves the proposed metrics and instructs implementation,
verification,submission and JOB_LOG update. The protocol is registered in spec.md
and config.json before replacement jobs. Use existing generated teacher reference
and frozen features; no new dataset/model/dependency. This filename is retained
for existing links and historical context; the amendment is no longer pending.

Registered placement report: IoU>=0.30 plus object-center-in-target placement,
continuous maximum target-category IoU,and retained original IoU>=0.50 for
comparison. Keep category confidence>=0.30 unless separately agreed. Preserve
all original E10/E11 outcomes and existing E12 quality gates; do not reinterpret
past failed runs as passing under a newly chosen rule.

Registered second distribution metric: KID,which is already present. FID and KID
need an explicit reference distribution. Existing frozen Inception features are
from torchvision ImageNet weights and current KID compares generated teacher
outputs. A Frechet distance computed from these same features must be labeled
as teacher-relative/torchvision-feature distance,not silently called a standard
real-image FID benchmark or an individual-image realism check. Standard FID
against real images requires registering real reference IDs/split/count,feature
implementation and preprocessing; no official test/confirmation archive can be
opened. Any missing dependency needs separate authorization before installing.

At64 development images per seed,report sample counts and uncertainty/limitations;
do not interpret small-set distances as a publication-scale realism benchmark.
The original [FID paper](https://proceedings.neurips.cc/paper/2017/hash/8a1d694707eb0fefe65871369074926d-Abstract.html)
compares generated to real distributions; [KID](https://arxiv.org/abs/1801.01401)
is a separate kernel distribution metric. Neither alone certifies the realism
of a particular image card.

Implementation: E12-only PlacementEvaluator records the frozen detector output
without an extra call,checks original0.50 CSR consistency,and normalizes int0/1
to the E12 boolean boundary. The report includes separate0.30/center rates with
Wilson intervals,mean max IoU,raw teacher-reference FID/KID and original calibrated
KID excess; failures stay in denominators and incomplete distances are null.
Next: full verification and immutable replacement submission per approved queue.
