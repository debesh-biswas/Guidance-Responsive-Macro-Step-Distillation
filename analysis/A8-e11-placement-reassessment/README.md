# A8 saved E11 reassessment and manual review

The E12 final report was completed and verified before this analysis. Both fresh student baseline quality gates pass; see [E12 report](../../experiments/E12-pixart-student-baselines/final-report/report.md).

[Generated reassessment report](report.md) and [compact result JSON](summary.json) include every requested method and seed. All768 saved E11 images were rescored identically with the frozen detector, without training or image generation. All5382 original source hashes remain unchanged, and every retained IoU≥0.50 label agrees with its original result. Full per-image transitions and actual detector boxes remain in the runtime output referenced by manifest.json.

Lowering the diagnostic IoU cutoff and checking object centers improve absolute placement rates, but neither reverses scalar's lead over learned response. Learned response retains its original MSE improvement and passes existing quality diagnostics. It fails the registered learned-above-scalar comparison under both revised measures. No student compatibility test is proposed or executed; original E11 remains negative and confirmation closed.

**The official IoU≥0.50 rule is unchanged.** The user will review all saved examples before deciding whether to revise placement criteria. Diagnostic results do not adopt a new threshold or reopen confirmation.

Manual review includes all192 paired cases (all3 seeds ×64 fixed development rows), four images per case in original order. The offline page shows exact prompts, actual target rectangles, original IoU≥0.50 labels, both diagnostic placement labels and continuous maximum IoU. Optional green overlays show only actual saved correct-category detector boxes above the frozen confidence floor. Images are copied byte-for-byte; overlays are browser graphics. No model runs in the builder or page.

Runtime page: `results/A8-e11-placement-reassessment/review/index.html`.
Portable download: `results/A8-e11-placement-reassessment/review/e11-manual-review.zip` (about225MiB). Extract the ZIP and open index.html; keep its images directory alongside it. Previous/next, arrow keys, case number and seed filter cover every case. No cherry-picked subset, network service, or metric-policy change is used.

Code: `src/guidance_benchmark/pixart/reassessment.py` (detector execution frozen47c4424) and `reassessment_gallery.py` (saved-only export). Hash manifests and job metadata accompany the reports. Large PNG/ZIP/score artifacts remain ignored; small reports and provenance are committed.
