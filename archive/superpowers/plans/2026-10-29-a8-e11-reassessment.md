# A8 saved E11 reassessment plan

**Spec:** analysis/A8-e11-placement-reassessment/spec.md, registeredcb8897d.
**Goal:** Verify E12 first,then score all768 saved E11 images with frozen detector only,and report a conditional compatibility proposal.
**Architecture:** One new isolated analysis module with lazy detector adapter,immutable input inventory,per-image atomic prediction commits,pure aggregation/decision and generated report. Reuse existing pure geometry only;do not change E11/E12 execution code or original artifacts.
**Constraints:** sequential2core tests/smokes,interop1;formal GPU inference SCC-only2cores/16GiB/1h;no generative/response/CLIP/Inception calls;no new dependencies,data splits,protected archives,deletion or push.

- [x] Verify E12 outputs/manifest/2760references,all6checkpoint records and bothqualitygates.
- [x] Allocate A8 fromcleantrackedmain,preserve sidechat-md,commit spec before inference.
- [x] Tests-first inventory/hash/pairing validation,paired metric/quality decisions,boundaries,failure denominators and cache resume/mismatch.
- [x] Implement detector-only adapter and resumable serial runner;no model imports/constructors except frozenRTDETR/processor within formal run.
- [x] Full supported suite,static/shell,tiny fake-detector fixture under2cores;fresh final review.
- [x] Commit verified code,prepare/checksum all original inputs,freeze executioncheckout,submitone shortSCCjob withabeemail,registerJOB_LOG before release.
- [x] Wait/check state/progress JSON only(no log monitoring),validate outputs/original-preservation hashes,generate all-method paired report.
- [x] Only ifjointrevisedrule passes:write small fixed8prompt TDM/GAD9601 compatibility proposal,no execution. Otherwise reportfailedgates.
- [x] Commit/merge bounded A8 unit into localmain,verifymerge,updateUPDATES/JOB_LOG;no push.

## User steering: complete manual review before any metric-policy change

The user will inspect all examples and decide whether to lower IoU. Official IoU≥0.50 remains unchanged. Within A8, add a saved-only offline review page containing every192paired case/768original PNG, exact prompts/targets, all three score labels, continuous maximum IoU and optional actual detector boxes. Export PNGs byte-for-byte in a portable ZIP; no model calls. Validate original/results preservation, complete four-way comparisons, prompt escaping, artifact and source-score integrity on reuse, full local suite and actual browser render. Gallery code is isolated from frozen detector execution47c4424.
