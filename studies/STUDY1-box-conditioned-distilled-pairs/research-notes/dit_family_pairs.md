# Box/layout-conditioned DiT / MM-DiT / flow models and their few-step distilled pairs

Research date: 2026-11-05. Budget: about 15 search/fetch calls. Items marked **[UNVERIFIED]** were not confirmed against a primary page in this session. They come from background knowledge or secondary summaries and need checking before anyone relies on them.

## Q1. FLUX.1-dev (slow) vs FLUX.1-schnell / turbo / hyper LoRAs: which trained box/layout methods exist, and do they load on the fast variant?

### Takeaway
InstanceAssemble (FireRedTeam, NeurIPS 2025) is the strongest concrete slow/fast pair found. One released FLUX weight set (`layout.pth` plus a LoRA) is loaded on FLUX.1-dev at 28 steps and on FLUX.1-schnell at 4 steps, and the official inference script supports both. CreatiLayout-FLUX (SiamLayout) and EliGen are trained on FLUX.1-dev only. I found no report of either being run on schnell or with the Turbo-Alpha or Hyper-SD LoRAs. ControlNet-Union-Pro does not take boxes as input: it takes dense maps such as canny, depth and pose.

### Cited Findings
- **InstanceAssemble** is FireRedTeam's official implementation of the NeurIPS 2025 paper on layout-aware generation via "instance assembling attention" (arXiv 2509.16691). It provides a textual-control version for SD3 and FLUX. The visual-control version and the training code are still on the TODO list. — [GitHub FireRedTeam/InstanceAssemble](https://github.com/FireRedTeam/InstanceAssemble); [HF FireRedTeam/InstanceAssemble README](https://huggingface.co/FireRedTeam/InstanceAssemble/blob/refs%2Fpr%2F2/README.md)
- InstanceAssemble's `inference.py` maps three model types to bases and steps. Both FLUX types read the **same** `./pretrained/flux` checkpoint dir (`layout.pth` + `pytorch_lora_weights.safetensors`), in bf16, with steps overridable via `--steps`:
  - `sd3` → `stabilityai/stable-diffusion-3-medium-diffusers`, 50 steps
  - `fluxdev` → `black-forest-labs/FLUX.1-dev`, 28 steps
  - `fluxschnell` → `black-forest-labs/FLUX.1-schnell`, 4 steps

  — [inference.py](https://raw.githubusercontent.com/FireRedTeam/InstanceAssemble/main/inference.py)
- InstanceAssemble feeds each instance's bounding box and content through a Layout Encoder into lightweight LoRA modules: about 71M parameters for SD3 and about 102M for Flux.1 (secondary summary). — [chatpaper summary](https://chatpaper.com/paper/190664)
- InstanceAssemble also releases the DenseLayout benchmark (about 5K images, 90K instances) and the Layout Grounding Score metric. Scoring needs GroundingDINO. — [GitHub](https://github.com/FireRedTeam/InstanceAssemble)
- **CreatiLayout / SiamLayout** (Fudan + ByteDance, arXiv 2412.03859) gives the layout modality its own MM-DiT branch ("Siamese"), which fuses with the image later. It comes with the LayoutSAM dataset (2.7M image-text pairs, 10.7M entities), the LayoutSAM-Eval benchmark, and the LayoutDesigner LLM planner. — [arXiv html v3](https://arxiv.org/html/2412.03859v3); [project page](https://creatilayout.github.io)
- CreatiLayout has released SiamLayout-SD3, SiamLayout-SD3-LoRA (2025-01-30) and SiamLayout-FLUX on FLUX.1-dev (2025-03-10), all in the HF repo `HuiZhang0812/CreatiLayout`. The README states no licence, VRAM or step count, and does not mention schnell or turbo. — [GitHub HuiZhang0812/CreatiLayout](https://github.com/HuiZhang0812/CreatiLayout)
- **EliGen** (Hong Zhang, Zhongjie Duan et al., ModelScope/ZJU, arXiv 2501.01097, Jan 2025) uses parameter-free "regional attention" that combines entity prompts with arbitrary-shaped masks. The authors say it works together with IP-Adapter, In-Context LoRA and MLLMs. — [arXiv abs](https://arxiv.org/abs/2501.01097)
- EliGen ships as a LoRA (Apache-2.0) and runs in DiffSynth-Studio. The model card does not name the base model or say anything about schnell or distilled models. The DiffSynth app loads it on a FLUX base. — [HF DiffSynth-Studio/Eligen](https://huggingface.co/DiffSynth-Studio/Eligen); [HF modelscope/EliGen](https://huggingface.co/modelscope/EliGen)
- EliGen's input is masks, not boxes. A box is just a rectangular mask, so boxes can be fed in.
- **3DIS-FLUX** (arXiv 2501.05131, Jan 2025, repo limuloo/3DIS) works in two stages. First, a trained layout-to-depth model produces a scene depth map. Then FLUX.1-depth-dev renders the image, with a training-free attention-mask controller. The HF listing says it works with fine-tuned FLUX models and LoRAs without extra training. So the box input enters a trained depth generator, and FLUX rendering itself is training-free. — [HF papers 2501.05131](https://huggingface.co/papers/2501.05131); [arXiv html](https://arxiv.org/html/2501.05131v1)
- **FLUX.1-dev-ControlNet-Union-Pro-2.0** (Shakker-Labs) supports canny, soft edge, depth, pose and gray; tile was removed. Its licence is `flux-1-dev-non-commercial-license`, and the example uses 30 steps at guidance 3.5. The card says nothing about schnell or turbo. — [HF card](https://huggingface.co/Shakker-Labs/FLUX.1-dev-ControlNet-Union-Pro-2.0)
- **Laytrol** (arXiv 2511.07934) copies pretrained MM-DiT parameters into a layout control network and trains on a FLUX-generated synthetic dataset. It argues that adapter-style layout methods drift in style and quality. The abstract names no base model, release or few-step results. — [arXiv abs](https://arxiv.org/abs/2511.07934); [arXiv html](https://arxiv.org/html/2511.07934v1)
- I found no CreatiLayout-specific reports about schnell or turbo LoRAs. A general thread notes that FLUX-dev LoRAs do not always transfer across FLUX variants. — [InstantX discussion](https://huggingface.co/spaces/InstantX/InstantCharacter/discussions/1); [SimpleTuner discussion](https://github.com/bghira/SimpleTuner/discussions/1238)
- **[UNVERIFIED]** These fast-variant and licence facts come from background knowledge and were not fetched this session:
  - FLUX.1-schnell is Apache-2.0 and runs in 1–4 steps.
  - FLUX.1-dev uses the FLUX.1 [dev] Non-Commercial License.
  - `alimama-creative/FLUX.1-Turbo-Alpha` is an 8-step LoRA for FLUX.1-dev.
  - `ByteDance/Hyper-SD` provides 8- and 16-step FLUX.1-dev LoRAs.
  - FLUX at 1024² in bf16 needs roughly 24 GB+ of VRAM without offload; the transformer is about 12B parameters.

  Check them at https://huggingface.co/black-forest-labs/FLUX.1-schnell, https://huggingface.co/alimama-creative/FLUX.1-Turbo-Alpha and https://huggingface.co/ByteDance/Hyper-SD.

### Inferences
- **Best FLUX pair:** InstanceAssemble with FLUX.1-dev (28 steps) vs FLUX.1-schnell (4 steps), using one adapter checkpoint. The adapter was presumably trained on dev and transferred to schnell. The README does not say which base it was trained on, so that is an inference from the shared `flux/` folder.
- **Second option for a "same-weights" pair:** CreatiLayout-FLUX or EliGen with FLUX.1-dev at full steps vs FLUX.1-dev + Turbo-Alpha/Hyper LoRA at 8 steps. The base weights stay the same and only a speed LoRA is stacked on top, which is more likely to preserve the adapter than moving to schnell. This is untested and no reports exist.
- **Licensing:** any FLUX.1-dev-based pair is non-commercial. Research use is fine.

### Gaps
- No quantitative layout metrics (mIoU or Layout Grounding Score on schnell vs dev) were found for InstanceAssemble. The paper may report them; I did not check.
- No VRAM figures were found for any of these adapters.
- I did not search for a "LayoutFLUX" model, and the regional-prompting repos are training-free, so out of scope.
- I did not check the FLUX.1-dev or schnell model cards directly.

## Q2. SD3 / SD3.5 Large vs SD3.5 Large Turbo / Medium: CreatiLayout-SD3, box ControlNets, Turbo compatibility

### Takeaway
SD3 has two trained box-conditioned adapters: SiamLayout-SD3 (plus a LoRA variant) and InstanceAssemble-SD3. InstanceAssemble targets SD3-Medium at 50 steps. Neither repo mentions SD3.5 Large Turbo, and I found no box adapter or box ControlNet trained for SD3.5 Large/Turbo. A Turbo pair would be an untested transfer.

### Cited Findings
- InstanceAssemble's SD3 path loads `stabilityai/stable-diffusion-3-medium-diffusers` at 50 steps. — [inference.py](https://raw.githubusercontent.com/FireRedTeam/InstanceAssemble/main/inference.py)
- CreatiLayout releases SiamLayout-SD3 and SiamLayout-SD3-LoRA. The README does not name the SD3 version (Medium vs 3.5). — [GitHub](https://github.com/HuiZhang0812/CreatiLayout)
- The CreatiLayout paper lists SD3, SD3.5 and FLUX.1 as MM-DiT backbones in its related-work section. — [arXiv html v3](https://arxiv.org/html/2412.03859v3)
- A search for SD3.5 Large Turbo box adapters returned none. The nearest results were LACONIC (a 3D box adapter, ICCV 2025, not SD3.5-specific) and OverLayBench (a benchmark). — [LACONIC](https://arxiv.org/html/2507.03257v1); [OverLayBench](https://arxiv.org/html/2509.19282v1)
- **[UNVERIFIED]** These facts were not fetched:
  - SD3.5 Large Turbo is an ADD-distilled 4-step model, with Large and Large Turbo under the Stability AI Community License.
  - SD3-Medium (2B) and SD3.5-Large (8B) have different architectures and widths, so SD3-Medium adapters will not load on SD3.5 Large or Turbo.
  - Stability published SD3.5 Large ControlNets (blur, canny, depth) but no box ControlNet.

### Inferences
- The SD3-Medium adapters (InstanceAssemble-SD3, SiamLayout-SD3 if it is Medium) have no matching official distilled SD3-Medium. SD3.5 Large Turbo is the distilled sibling of SD3.5 Large, not of SD3-Medium. So the SD3 family has **no ready slow/fast box pair**.

### Gaps
- I did not confirm which SD3 variant SiamLayout-SD3 was trained on (check `HuiZhang0812/CreatiLayout` config files).
- I did not verify a community few-step SD3-Medium distillation (e.g. via Hyper-SD or a flash variant).

## Q3. PixArt-α vs PixArt-δ (LCM) with ControlNet-Transformer; PixArt-Σ: any box/layout conditioning?

### Takeaway
PixArt-LCM (4 steps, openrail++) is a real distilled pair for PixArt-α. Its ControlNet-Transformer takes dense maps such as HED edges, not boxes. I found no trained box/layout module for PixArt-α, δ or Σ.

### Cited Findings
- `PixArt-alpha/PixArt-LCM-XL-2-1024-MS` runs with `num_inference_steps=4` and `guidance_scale=0`. It is benchmarked against standard PixArt at 14 steps, under the CreativeML Open RAIL++-M licence. The card suggests CPU offload for low VRAM and does not discuss ControlNet compatibility. — [HF card](https://huggingface.co/PixArt-alpha/PixArt-LCM-XL-2-1024-MS)
- A general search for PixArt layout/bbox found only training-free loss-guidance work and no PixArt layout adapter. — [arXiv 2405.14101](https://arxiv.org/html/2405.14101v2)
- **[UNVERIFIED]** The PixArt-δ ControlNet-Transformer was trained with HED edge conditions (PixArt-δ paper, arXiv 2401.05252).

### Inferences
- PixArt is a poor fit for box conditioning without training a new box adapter. The model is small (about 0.6B), which would make such training cheap.

### Gaps
- I did not check the PixArt-δ paper for results with LCM and ControlNet combined.

## Q4. SANA vs SANA-Sprint (1–4 steps) with SANA ControlNet; any layout/box conditioning

### Takeaway
SANA-Sprint (sCM + LADD, 1–4 steps) has a ControlNet integration, but only HED edge conditioning is reported (about 0.25 s at 1024² on H100). I found no box/layout module for SANA.

### Cited Findings
- SANA-Sprint uses hybrid sCM + LADD distillation to cut inference from about 20 steps to 1–4. With ControlNet it reaches about 0.25 s per 1024² image on an H100. It reports 7.59 FID and 0.74 GenEval at 1 step, ahead of FLUX-schnell. — [arXiv 2503.09641 html](https://arxiv.org/html/2503.09641v3); [HF papers](https://huggingface.co/papers/2503.09641)
- A secondary summary says ControlNet was evaluated only with HED. — [papernotes](https://en.papernotes.org/ICCV2025/image_generation/sana-sprint_one-step_diffusion_with_continuous-time_consistency_distillation/)

### Inferences
- SANA/SANA-Sprint is the cleanest slow/fast pair with a ControlNet recipe that transfers. But a box input would need a new box-to-dense-map stage or a trained box ControlNet.

### Gaps
- I did not verify whether the SANA-Sprint ControlNet weights are public, or their licence.

## Q5. Other families (HunyuanDiT, Lumina, Kolors, Qwen-Image, etc.): both a box module and a distilled variant

### Takeaway
Qwen-Image (MM-DiT, about 20B) qualifies. It has trained entity/mask-conditioned EliGen LoRAs (V1 Aug 2025, V2 Aug 21 2025, EliGen-Poster Sep 2025) and a distilled 4- or 8-step Lightning LoRA. Both are LoRAs on the same base. I found no report that the two have been combined.

### Cited Findings
- DiffSynth-Studio open-sourced `DiffSynth-Studio/Qwen-Image-EliGen` (2025-08-07) and `Qwen-Image-EliGen-V2` (2025-08-21). V2 is a LoRA controlling the position and shape of each entity via per-entity text and mask (`eligen_entity_prompts`, `eligen_entity_masks`), trained on Qwen-Image self-generated data. — [HF Qwen-Image-EliGen-V2 README](https://huggingface.co/DiffSynth-Studio/Qwen-Image-EliGen-V2/blob/main/README_from_modelscope.md)
- Qwen-Image-Lightning 8-step V1.1 is a distilled LoRA (`lightx2v/Qwen-Image-Lightning`). It is used on `Qwen/Qwen-Image` with 8 steps, guidance 1.0 and a custom scheduler. — [HF Space app.py](https://huggingface.co/spaces/instaagent/Qwen-Image-Fast-8steps/blob/main/app.py); [Runware listing](https://runware.ai/models/qwen-image-lightning-8-steps-v1-1)
- A search returned nothing on EliGen + Lightning together. — (search "Qwen-Image-Lightning EliGen compatible", no relevant hits)
- **[UNVERIFIED]** Qwen-Image is Apache-2.0, and Lightning also has 4-step LoRAs. Qwen-Image's size (about 20B) implies more than 40 GB of VRAM in bf16 without offload or quantization.

### Inferences
- Qwen-Image-EliGen-V2 at about 30–50 steps vs the same plus the Lightning LoRA at 4–8 steps is a plausible "same base, stacked LoRAs" pair under a permissive licence. But it is heavy on VRAM and untested.
- I did not research HunyuanDiT, Lumina or Kolors box modules. None surfaced.

### Gaps
- The EliGen + Lightning interaction is unknown, and LoRA merging may weaken layout adherence.
- I did not check HunyuanDiT (which has distilled variants) or Kolors for box modules.

## Summary table (slow/fast pairs with trained box/layout input)

| Family | Box/layout module (trained) | Slow | Fast | Plug-in w/o retraining on fast? | Licence | Evidence of box control surviving |
|---|---|---|---|---|---|---|
| FLUX.1 | InstanceAssemble-FLUX ([repo](https://github.com/FireRedTeam/InstanceAssemble)) | FLUX.1-dev, 28 steps | FLUX.1-schnell, 4 steps | **Yes, official** (same `flux/` weights, `--model_type fluxschnell`) | adapter: not stated; dev non-commercial, schnell Apache-2.0 [UNVERIFIED] | Supported by official script; no quantitative schnell numbers found |
| FLUX.1 | CreatiLayout SiamLayout-FLUX ([repo](https://github.com/HuiZhang0812/CreatiLayout)) | FLUX.1-dev | schnell / Turbo-Alpha / Hyper LoRA | Unknown, no reports | not stated; dev non-commercial | None |
| FLUX.1 | EliGen LoRA (masks; [HF](https://huggingface.co/DiffSynth-Studio/Eligen)) | FLUX.1-dev (inferred) | Turbo/Hyper LoRA | Unknown | Apache-2.0 (LoRA) | None |
| FLUX.1 | 3DIS-FLUX (layout→depth trained, render training-free; [paper](https://arxiv.org/html/2501.05131v1)) | FLUX.1-depth-dev | n/a | claims to work with FLUX fine-tunes/LoRAs | not checked | None |
| SD3 | InstanceAssemble-SD3, SiamLayout-SD3(-LoRA) | SD3-Medium, 50 steps | no official distilled SD3-Medium; SD3.5 Large Turbo is a different arch [UNVERIFIED] | No | not checked | None |
| Qwen-Image | EliGen-V2 LoRA (masks; [HF](https://huggingface.co/DiffSynth-Studio/Qwen-Image-EliGen-V2/blob/main/README_from_modelscope.md)) | Qwen-Image | Qwen-Image-Lightning 4/8-step LoRA | Untested stack | Apache-2.0 [UNVERIFIED] | None |
| PixArt | none found (ControlNet = HED) | PixArt-α | PixArt-LCM, 4 steps | n/a | openrail++ | n/a |
| SANA | none found (ControlNet = HED) | SANA | SANA-Sprint, 1–4 steps | n/a | not checked | n/a |
