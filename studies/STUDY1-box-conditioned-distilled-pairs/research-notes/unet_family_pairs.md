# Box/Layout-Conditioned U-Net Stable Diffusion Models and Few-Step Distilled Pairings (SD1.x / SD2.x / SDXL)

Research date: 2026-11-05. Budget: about 17 tool calls. Items marked **[UNVERIFIED]** come from background knowledge or search snippets I did not confirm on a primary page. Do not cite them without checking.

## Q1. Which box-conditioned models (box/layout is a trained INPUT) exist on U-Net SD bases, with public repos/checkpoints?

### Takeaway
The public box-input models with released weights are almost all SD1.4/1.5: GLIGEN, InstanceDiffusion, MIGC/MIGC++, ReCo and GeoDiffusion. The only public SDXL box adapter I found is the community `jiuntian/gligen-xl-1024` (IGLIGEN-XL). BoxDiff is training-free and does not fit the criteria.

### Cited Findings
- **GLIGEN (CVPR 2023).** Freezes a pretrained T2I model and adds trainable gated Transformer (gated self-attention) layers. Its grounding tokens carry the entity's semantics plus its box or keypoints — [GLIGEN CVPR paper](https://openaccess.thecvf.com/content/CVPR2023/papers/Li_GLIGEN_Open-Set_Grounded_Text-to-Image_Generation_CVPR_2023_paper.pdf); [arXiv 2301.07093](https://arxiv.org/abs/2301.07093); [project page](https://gligen.github.io/); [official repo gligen/GLIGEN](https://github.com/gligen/GLIGEN).
- In diffusers, GLIGEN layout-to-image fails with a standard SD checkpoint. The resolution of the closed issue was to load a GLIGEN-specific checkpoint, i.e. a full UNet that contains the fuser layers — [diffusers issue #7589](https://github.com/huggingface/diffusers/issues/7589).
- ComfyUI ships native "GLIGEN Textbox Apply" nodes that load a pruned textbox GLIGEN model from `models/gligen` and apply it to the prompt conditioning. This works as an add-on to SD1.5 checkpoints — [ComfyUI discussion #540](https://github.com/comfyanonymous/ComfyUI/discussions/540); [ComfyUI wiki GLIGEN workflow](https://comfyui-wiki.com/en/workflows/gligen).
- **IGLIGEN / GLIGEN-XL (community, SDXL).** The repo `jiuntian/igligen-xl` provides the SDXL GLIGEN adapter `jiuntian/gligen-xl-1024`, used through a custom `StableDiffusionXLGLIGENPipeline` (`pipeline_gligen_sdxl.py`), and also `jiuntian/interactdiffusion-xl-1024`. Training was 500k steps at 512² (about 6 days on 8×A100), then 100k steps at 1024² (about 3.14 days on 8×A100), on SA-1B with LLaVA captions. The repo is Apache-2.0, and SA-1B has its own terms. The README example uses 50 inference steps and does not mention LCM, Turbo or Lightning — [jiuntian/igligen-xl](https://github.com/jiuntian/igligen-xl). The SD1.x/2.x training reimplementation lives at [TonyLianLong/igligen](https://github.com/TonyLianLong/igligen).
- **InstanceDiffusion (CVPR 2024).** Trained from SD1.5 (`v1-5-pruned-emaonly`). Checkpoint `xudongw/InstanceDiffusion` (`instancediffusion_sd15.pth`), with a diffusers port `kyeongry/instancediffusion_sd15` (`StableDiffusionINSTDIFFPipeline`). It has an optional SDXL refiner "cascade" stage that was not used in the paper's quantitative evaluations. Examples use 50 steps, CFG 7.5, alpha 0.8 and `mis` < 0.4. Apache-2.0, though the CLIP/BLIP/SD/GLIGEN components keep their own licences. It has no LCM/Turbo/distillation support — [frank-xwang/InstanceDiffusion](https://github.com/frank-xwang/InstanceDiffusion). Instance conditioning uses gated self-attention similar to GLIGEN — [MIGC++ arXiv 2407.02329](https://arxiv.org/html/2407.02329v2).
- A third-party ComfyUI port says the InstanceDiffusion models were "baked inside of StableDiffusion 1.5" and are meant for use with "other SD1.5 checkpoints". The README says nothing about steps or samplers. Apache-2.0 — [logtd/ComfyUI-InstanceDiffusion](https://github.com/logtd/ComfyUI-InstanceDiffusion).
- **MIGC / MIGC++ (CVPR 2024; TPAMI 2025).** A plug-and-play controller in the cross-attention layers. Checkpoints are `MIGC_SD14.ckpt` (219M), which "can be used directly for the SD1.5 model", and `MIGC++_SD14.ckpt` (191M, re-implemented weights; box + mask control). The README suggests swapping in community bases (RV60B1, Cetus-Mix, Ghost) and says it combines with LoRA. SD1.5, SD2 and SDXL weights remain unchecked TODOs. It never mentions LCM or few-step sampling — [limuloo/MIGC](https://github.com/limuloo/MIGC); [MIGC CVPR paper](https://openaccess.thecvf.com/content/CVPR2024/papers/Zhou_MIGC_Multi-Instance_Generation_Controller_for_Text-to-Image_Synthesis_CVPR_2024_paper.pdf); [MIGC++ arXiv](https://arxiv.org/pdf/2407.02329).
- **ReCo.** Adds four position tokens per region and fine-tunes the full SD model, mainly from `sd-v1-4-full-ema.ckpt`. MIT licence — [microsoft/ReCo](https://github.com/microsoft/ReCo); [arXiv 2211.15518](https://www.arxiv.org/pdf/2211.15518).
- **GeoDiffusion.** Encodes boxes as text-prompt location tokens and fine-tunes SD v1-5 to generate detection data. Checkpoints: `KaiChen1998/geodiffusion-nuimages-256x256`, `KaiChen1998/geodiffusion-coco-stuff-512x512` — [HF model card](https://huggingface.co/KaiChen1998/geodiffusion-coco-stuff-512x512/raw/main/README.md); [nuImages card](https://huggingface.co/KaiChen1998/geodiffusion-nuimages-256x256/blob/main/README.md).
- **LayoutDiffusion (CVPR 2023).** A layout-to-image diffusion model conditioned on box plus category — [CVPR paper](https://openaccess.thecvf.com/content/CVPR2023/papers/Zheng_LayoutDiffusion_Controllable_Diffusion_Model_for_Layout-to-image_Generation_CVPR_2023_paper.pdf).
- **A rich-context SDXL layout model (NeurIPS 2024).** Fine-tunes SDXL for layout conditioning and reports beating GLIGEN on object-label alignment and layout fidelity. Its best numbers are at 512, which the authors call sub-optimal for SDXL — [NeurIPS 2024 paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/71ad539a57b1fd49b19e5c80070cb8b9-Paper-Conference.pdf).
- **Benchmarks.** 7Bench finds that GLIGEN does best in most scenarios among the layout-guided SD methods, and that all methods struggle with small boxes — [7Bench arXiv 2508.12919](https://arxiv.org/pdf/2508.12919). LSReGen reports that GLIGEN keeps layout at 512² but loses it at large resolutions — [LSReGen arXiv 2407.15066](https://arxiv.org/pdf/2407.15066).
- Other relevant layout methods: 3DIS (depth-driven decoupled instance synthesis) — [arXiv 2410.12669](https://arxiv.org/html/2410.12669); IFAdapter — [arXiv 2409.08240](https://arxiv.org/pdf/2409.08240); OverLayBench, a benchmark for dense overlaps — [arXiv 2509.19282](https://arxiv.org/pdf/2509.19282).

### Inferences
- **BoxDiff does NOT fit.** It is a training-free cross-attention guidance method (ICCV 2023) with no trained box input. **[UNVERIFIED in this session; well known]** Exclude it, together with Attention-Refocusing, Layout-Guidance and R&B.
- **LayoutGPT does NOT fit** as a box-conditioned generator. It is an LLM that produces layouts and delegates rendering to a layout-to-image model such as GLIGEN. **[UNVERIFIED in this session]**
- **Ranni (CVPR 2024, ali-vilab)** conditions on an LLM-produced "semantic panel" of boxes, colours and keypoints, on an SD2.1-class base. **[UNVERIFIED: my search returned nothing for Ranni.]**
- **CreatiLayout** targets MM-DiT bases (SD3 / FLUX), so it is out of scope for the U-Net family. **[UNVERIFIED]** 3DIS renders with other backbones rather than a U-Net box adapter. **[UNVERIFIED for its exact renderer]**
- **LayoutDiffusion** is not an SD-based adapter as far as I know (it is trained on its own backbone), so no SD distilled pair exists for it. **[UNVERIFIED]**
- **Best adapter-style candidates for pairing**, i.e. a frozen base with added layers, are GLIGEN (SD1.4/1.5, SDXL via IGLIGEN-XL), InstanceDiffusion (SD1.5) and MIGC/MIGC++ (SD1.4/1.5). ReCo and GeoDiffusion are full fine-tunes, so their whole UNet differs from base SD and a base-trained distillation LoRA is less likely to transfer.

### Gaps
- I could not fetch the diffusers GLIGEN pipeline doc page (404 at `/docs/diffusers/main/en/api/pipelines/gligen`), so the checkpoint IDs `masterful/gligen-1-4-generation-text-box` and `masterful/gligen-1-4-inpainting-text-box` are **[UNVERIFIED in this session]**.
- I did not verify licences for GLIGEN (official repo), MIGC or GeoDiffusion.
- I found no published GPU-memory figures for any of these models at 512² or 1024².
- I did not confirm whether official GLIGEN released SD2.x weights. Snippet text attributed SD2.0/2.1 coverage to the GLIGEN/IGLIGEN line, but the fetched README did not state it.

## Q2. Few-step distilled bases/LoRAs for the same backbones, and which adapters they are documented to work with

### Takeaway
Officially documented compatibility is limited to LoRA, ControlNet, T2I-Adapter and AnimateDiff: LCM/LCM-LoRA in the diffusers docs, and Hyper-SD on its model card. No distillation release documents GLIGEN-style gated-attention box adapters.

### Cited Findings
- LCM and LCM-LoRA are available for SD1.5, SDXL and SSD-1B (`latent-consistency/lcm-lora-sdv1-5`, `latent-consistency/lcm-lora-sdxl`, `latent-consistency/lcm-sdxl`). They generate in 2–4 steps. LCM-LoRA works best at CFG 1.0–2.0 and produces artifacts at high guidance. Negative prompts have no effect with LCM — [diffusers LCM guide](https://huggingface.co/docs/diffusers/main/en/using-diffusers/inference_with_lcm).
- The same diffusers guide states that "LCMs are compatible with adapters like LoRA, ControlNet, T2I-Adapter, and AnimateDiff". Documented examples:
  - `lllyasviel/sd-controlnet-canny` with `SimianLuo/LCM_Dreamshaper_v7`, 4 steps.
  - The same ControlNet with SD1.5 + `lcm-lora-sdv1-5`, 4 steps, CFG 1.5, `controlnet_conditioning_scale` 0.8.
  - `TencentARC/t2i-adapter-canny-sdxl-1.0` with `lcm-sdxl` or `lcm-lora-sdxl`, 4 steps, `adapter_conditioning_scale` 0.8 — [diffusers LCM guide](https://huggingface.co/docs/diffusers/main/en/using-diffusers/inference_with_lcm).
- The LCM-LoRA paper presents the LoRA as a universal acceleration module that generalizes across fine-tuned SD models and LoRAs without extra training — [LCM-LoRA arXiv 2311.05556](https://arxiv.org/pdf/2311.05556).
- **Hyper-SD (ByteDance)** releases SD1.5 and SDXL LoRAs:
  - 1/2/4/8-step LoRAs.
  - 8- and 12-step CFG-preserving LoRAs (CFG 5–8).
  - A unified 1-step LoRA run with TCDScheduler.
  - An SDXL 1-step UNet.

  The card says Hyper-SD is "highly compatible and work well with different base models and controlnets". It shows Canny ControlNet examples (`diffusers/controlnet-canny-sdxl-1.0`, `lllyasviel/control_v11p_sd15_canny`) at 2–4 steps. The licence is not shown on the fetched card — [ByteDance/Hyper-SD](https://huggingface.co/ByteDance/Hyper-SD).
- **CCM (ICML 2024)** studies adding controls to consistency models directly. Transferring a diffusion-model ControlNet to an LCM works for high-level semantic control but struggles with low-level detail and realism. Training a ControlNet with consistency training, or a lightweight adapter trained under consistency training, gives better results — [CCM arXiv 2312.06971](https://arxiv.org/pdf/2312.06971); [PMLR v235](https://proceedings.mlr.press/v235/xiao24h.html); [project page](https://swiftforce.github.io/CCM).
- A third-party issue compares SDXL-Turbo, SDXL-Lightning and LCM-LoRA for low-step generation. It flags the SDXL-Turbo licence as a commercial-use question and lists LCM-LoRA as the "adapter-only" path — [ThinkFlowLab/vllm-omni-mlx #97](https://github.com/ThinkFlowLab/vllm-omni-mlx/issues/97).

### Inferences
- The following are **[UNVERIFIED in this session; from background knowledge]**:
  - SD-Turbo is distilled from SD2.1 (512²) and SDXL-Turbo from SDXL (512²), both by ADD under the Stability AI non-commercial research community licence, at 1–4 steps.
  - SDXL-Lightning (`ByteDance/SDXL-Lightning`) offers 1/2/4/8-step LoRAs and UNets, under openrail++.
  - TCD (`h1t/TCD-SD15`, `h1t/TCD-SDXL-LoRA`) is LoRA-based at 2–8 steps.
  - DMD2 (`tianweiy/DMD2`) provides SDXL 1/4-step UNet and LoRA, plus SD1.5.
  - PCM (`wangfuyun/PCM_Weights`) provides SD1.5 and SDXL LoRAs.
- **Naming the clean pairs:**
  - GLIGEN-SD1.4 + LCM-LoRA-SD1.5 / Hyper-SD15 / TCD-SD15.
  - InstanceDiffusion-SD1.5 + the same LoRAs.
  - MIGC-SD1.4 + the same LoRAs.
  - GLIGEN-XL-1024 + LCM-LoRA-SDXL / SDXL-Lightning LoRA / Hyper-SDXL / DMD2-SDXL LoRA / TCD-SDXL.
  - A Turbo pairing has no matching box adapter: there is no SD2.1 box adapter I could confirm, and SDXL-Turbo's 512² regime does not match GLIGEN-XL's 1024² training.

### Gaps
- I did not fetch the model cards for SDXL-Lightning, TCD, DMD2, PCM or SD-Turbo, so their licences and step counts are not confirmed here.

## Q3. Can the box module plug into the distilled checkpoint/LoRA without retraining, and is there any public evidence of GLIGEN / InstanceDiffusion / MIGC + LCM / Turbo / Lightning working or failing?

### Takeaway
I found **no public paper, issue, benchmark or demo** that quantitatively reports box-control fidelity for GLIGEN, InstanceDiffusion or MIGC combined with LCM-LoRA, Turbo, Lightning, Hyper-SD, TCD, DMD2 or PCM. The only trace is one anecdotal user remark that LoRA support in a GLIGEN GUI lets them use the LCM sampler. Whether box control survives few-step distillation is an open, unmeasured question, which makes it a gap this project could fill.

### Cited Findings
- **gligen-gui issue #5 (Feb 17, 2024).** A user writes: "Very good idead to add Lora-functionality, so one can use LCM-sampler too, which generates pretty very fast." There are no reported results, metrics or maintainer follow-up on LCM — [mut-ex/gligen-gui #5](https://github.com/mut-ex/gligen-gui/issues/5).
- The official GLIGEN issue tracker shows open items on inference, scheduled sampling and convergence, but none on few-step samplers (search snippet) — [gligen/GLIGEN issues](https://github.com/gligen/GLIGEN/issues).
- InstanceDiffusion's only LCM-related mention is its ComfyUI demo videos, which used AnimateDiff + AnimateLCM as a workflow component. They did not evaluate InstanceDiffusion box fidelity under LCM — [frank-xwang/InstanceDiffusion](https://github.com/frank-xwang/InstanceDiffusion).
- None of these READMEs or papers mention LCM, Turbo, Lightning or any distillation: MIGC/MIGC++ ([repo](https://github.com/limuloo/MIGC)), IGLIGEN-XL ([repo](https://github.com/jiuntian/igligen-xl)), InstanceDiffusion ([repo](https://github.com/frank-xwang/InstanceDiffusion)).
- **The closest analogue evidence is CCM:** directly transferring a diffusion-trained control module to an LCM keeps high-level semantic control but degrades low-level control. Box layout is arguably "high-level" — [CCM arXiv 2312.06971](https://arxiv.org/html/2312.06971v1).
- An ICCV 2025 joint layout-to-image + detection paper uses a single-step denoising strategy to speed up layout-to-image synthesis inside its training cycle. It is not a released few-step box generator — [ICCV 2025 Cai et al.](https://openaccess.thecvf.com/content/ICCV2025/papers/Cai_Cycle-Consistent_Learning_for_Joint_Layout-to-Image_Generation_and_Object_Detection_ICCV_2025_paper.pdf).

### Inferences
- **Mechanical plug-in feasibility** is my reasoning, not a reported result.
  - GLIGEN in diffusers ships a full UNet (SD1.4 base + gated self-attention). LCM-LoRA, Hyper-SD15 and TCD-SD15 target the standard attention/conv layers, so `load_lora_weights` should apply without retraining.
  - The LoRA's base is SD1.5 while GLIGEN's is SD1.4. They share the same architecture, and the LCM-LoRA paper claims transfer to fine-tunes.
  - In ComfyUI, GLIGEN textbox models apply to any SD1.5 checkpoint ([ComfyUI #540](https://github.com/comfyanonymous/ComfyUI/discussions/540)), so stacking LCM-LoRA is mechanically trivial there. The gligen-gui anecdote suggests users did this.
  - MIGC explicitly claims LoRA compatibility ([repo](https://github.com/limuloo/MIGC)). InstanceDiffusion's ComfyUI port targets "other SD1.5 checkpoints" ([repo](https://github.com/logtd/ComfyUI-InstanceDiffusion)).
- **Expected failure modes to test:**
  1. GLIGEN's scheduled sampling turns the gated layers on only for an early fraction of steps. With 2–4 steps, that fraction may cover 0–1 steps, which could weaken or overshoot layout. **[GLIGEN scheduled sampling exists per the issue-tracker snippet; its few-step effect is unmeasured.]**
  2. The gated layers were trained against the teacher's multi-step denoising distribution. The distilled UNet's features at large-jump timesteps are off-distribution, so control degradation is plausible (consistent with CCM).
  3. CFG-free distilled models (Turbo, Lightning, LCM-LoRA at CFG ≈ 1) remove the CFG amplification that GLIGEN/InstanceDiffusion rely on at CFG 7.5.
  4. Small-box failures, already common at 50 steps per 7Bench, will likely get worse.
- **Recommended concrete pairs for an experiment**, in order of ease:
  - (a) GLIGEN-SD1.4 (diffusers) + `lcm-lora-sdv1-5`, 4 steps, vs a 50-step teacher.
  - (b) InstanceDiffusion-SD1.5 + `lcm-lora-sdv1-5` or Hyper-SD15.
  - (c) MIGC-SD1.4/1.5 + `lcm-lora-sdv1-5`.
  - (d) `jiuntian/gligen-xl-1024` + `lcm-lora-sdxl` / SDXL-Lightning 4-step LoRA / DMD2-SDXL LoRA at 1024².

  Measure box fidelity with YOLO/Grounding-DINO AP or mIoU (the GLIGEN-style metric — [GLIGEN paper](https://openaccess.thecvf.com/content/CVPR2023/papers/Li_GLIGEN_Open-Set_Grounded_Text-to-Image_Generation_CVPR_2023_paper.pdf)).
- **GPU memory (rough expectation, [UNVERIFIED])**: SD1.x fp16 inference at 512² typically fits in about 4–6 GB, and SDXL fp16 at 1024² in about 8–12 GB. Adapters add a few hundred MB (MIGC ckpt 219M). I found no measured figures.

### Gaps
- No public quantitative or qualitative report exists of box-fidelity retention for any GLIGEN / InstanceDiffusion / MIGC / GLIGEN-XL × LCM / Turbo / Lightning / Hyper / TCD / DMD2 / PCM pair. I searched GitHub issues, papers and community sources and found nothing beyond the gligen-gui anecdote. Reddit and Civitai results were not surfaced by search.
- There is no distilled box-conditioned checkpoint (e.g. "GLIGEN-LCM") that I could find.

## Q4. Related: segmentation/layout-map ControlNets and T2I-Adapters with LCM / Turbo / Lightning (maps, not boxes)

### Takeaway
Map-conditioned controls (seg, canny, depth) have documented few-step compatibility. They are **related, but they take maps, not boxes**. A box layout can be rasterized into a seg map, but these models do not condition on box-plus-phrase tokens.

### Cited Findings
- LCM / LCM-LoRA + ControlNet (SD1.5 canny) and + T2I-Adapter (SDXL canny) at 4 steps are documented officially — [diffusers LCM guide](https://huggingface.co/docs/diffusers/main/en/using-diffusers/inference_with_lcm).
- Hyper-SD LoRAs + Canny ControlNet (SD1.5 and SDXL) at 1–4 steps are documented on the model card — [ByteDance/Hyper-SD](https://huggingface.co/ByteDance/Hyper-SD).
- Directly transferring ControlNet to an LCM keeps semantic control but loses low-level control. Consistency-trained ControlNets or adapters fix this — [CCM](https://arxiv.org/pdf/2312.06971).

### Inferences
- `lllyasviel/control_v11p_sd15_seg` (ADE20K-palette seg maps) should pair with LCM-LoRA-SD1.5 the same way the canny example does. Classify it as "related, maps not boxes". **[Seg-specific few-step use UNVERIFIED]**
- For this project, map ControlNets are a useful positive control: their few-step transfer is documented, while box adapters' transfer is unmeasured.

### Gaps
- I did not verify seg-ControlNet + Turbo/Lightning examples specifically, nor licences of the seg ControlNet / T2I-Adapter checkpoints.
