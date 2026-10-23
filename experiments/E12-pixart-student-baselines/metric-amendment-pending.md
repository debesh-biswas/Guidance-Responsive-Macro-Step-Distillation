# Metric amendment pending — no replacement jobs submitted

User requests relaxed IoU/placement evaluation and FID plus a second realism
metric before resubmission. An asynchronous clarification is pending. The
existing E12 scheduling amendment is verified; the scientific metric amendment
is not registered or implemented yet.

Proposed placement report: IoU>=0.30 plus object-center-in-target placement,
continuous maximum target-category IoU,and retained original IoU>=0.50 for
comparison. Keep category confidence>=0.30 unless separately agreed. Preserve
all original E10/E11 outcomes and existing E12 quality gates; do not reinterpret
past failed runs as passing under a newly chosen rule.

Proposed second distribution metric: KID,which is already present. FID and KID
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

Next: settle the requested IoU threshold/other placement changes,the second
metric and real-versus-teacher reference; register and test that bounded E12
amendment before creating the replacement execution checkout and submitting.
