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
- [ ] Commit verified code,prepare/checksum all original inputs,freeze executioncheckout,submitone shortSCCjob withabeemail,registerJOB_LOG before release.
- [ ] Wait/check state/progress JSON only(no log monitoring),validate outputs/original-preservation hashes,generate all-method paired report.
- [ ] Only ifjointrevisedrule passes:write small fixed8prompt TDM/GAD9601 compatibility proposal,no execution. Otherwise reportfailedgates.
- [ ] Commit/merge bounded A8 unit into localmain,verifymerge,updateUPDATES/JOB_LOG;no push.
