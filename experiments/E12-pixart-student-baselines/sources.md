# E12 sources

Frozen teacher/evaluators and COCO annotation licences: inherit E10 sources.md.
Training code: MIT-licensed Hannah1102/GAD at M2's pinned commit; its TDM derivation
and Apache-header/licence ambiguity remain documented in docs/research/gad.
Original teacher is OpenRAIL++; no new pretrained weights or runtime dependencies.
The fresh plain/GAD students initialize the original teacher,never the released
GAD checkpoint. This is a controlled adaptation,not a claim of paper reproduction.

Primary method: https://arxiv.org/html/2606.01651
Code: https://github.com/Hannah1102/GAD
Predecessor: https://arxiv.org/abs/2503.06674
