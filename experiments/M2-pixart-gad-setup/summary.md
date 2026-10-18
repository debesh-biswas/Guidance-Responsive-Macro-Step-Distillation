# M2 infrastructure smoke results

STATUS: completed infrastructure smoke; no scientific quality claim.

Source: [job 8157531](jobs/8157531.json), executed Git `4b68f244134599aa0890f1a7a360621e646171bf`.
Scheduler runtime: 1287 seconds (0.3575 GPU-hours); exit status 0.

| Condition | Iterations | Applied student / fake updates | Mean compute seconds/iteration | Peak allocated GiB |
|---|---:|---:|---:|---:|
|gad|20|17 / 20|18.201145|30.962063|
|tdm|20|17 / 20|12.837463|22.306944|

Both arms used batch64, precomputed T5 embeddings off GPU,8-bit Adam and gradient checkpointing (fallback3). GAD attempts0/1/2 OOM and remain reported. Student/fake each have 610856096 parameters. Three FP16 student optimizer steps were skipped in each arm:20 iterations are17 applied student updates, not20. Compute timing excludes checkpoint writes.

## Saved-image inference timing

These are eight fixed selection prompts, one image at a time, from the successful A10080GB run. Values include the first image; std is across prompts (ddof=1), not uncertainty across independent training seeds. Denoising timing excludes tokenization, decoding and evaluation.

| Generator | Mean denoising seconds/image | Sample std | Images |
|---|---:|---:|---:|
|teacher|1.486735|0.158772|8|
|gad|0.145556|0.001632|8|
|tdm|0.144565|0.002380|8|

Teacher:20 upstream900-axis steps, CFG4.5 (40 transformer forwards). Students:4 upstream steps, no inference CFG. These measurements do not establish quality, standard DPM-sampler compatibility or a matched-quality speedup. Future guidance backward-pass cost is unmeasured; budget with an explicit overhead assumption.

## Artifacts and limitations

- Successful root: `results/M2-pixart-gad-setup-tracker-fix/`;24 image tiles, three eight-tile grids and one combined comparison grid. All28 image hashes verified; final checkpoint-pointer targets exist for both arms.
- Prior failed jobs8153591 (capacity guard) and8155029 (tracker initialization) remain in JOB_LOG and jobs/. No failures omitted.
- Recoverable atomic two-model/two-optimizer/scaler/scheduler/RNG/batch checkpoints passed CPU round-trip/integrity tests. Actual CUDA interruption/resume and48GB-device fit were not tested; this success used an A10080GB.
- FP16 skipped steps and nondeterministic attention warnings are disclosed. No image quality was judged from the twenty-iteration TDM output. No confirmation/test data was used.
- External GAD source is pinned and unmodified; the TDM derivation licence gap remains disclosed. Source/config/split changes correctly reject old recovery; historical execution uses the recorded clean commit.

Regenerate with the two-core guard and module `experiments.M2-pixart-gad-setup.summarize`. Planning JSON is derived from the same record. E10 requires a separate approved specification; this summary authorizes no model run.
