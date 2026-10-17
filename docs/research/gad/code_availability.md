# GAD (arXiv 2606.01651) code, configs and checkpoint availability for the PixArt-α + TDM setting

Checked 2026-10-15 using the GitHub REST API, the Hugging Face Hub API, the arXiv API and the arXiv HTML (v1) via curl. The `gh` CLI was not installed, so the same endpoints were queried with curl.

## Does github.com/Hannah1102/GAD exist, what does it contain, and which settings does it cover?

### Takeaway
Yes. It is a real, MIT-licensed repository with one working training script, `train_gad_distillation.py`. The script covers **only the TDM / PixArt-α-512 setting**. It is a modified copy of TDM's `train_tdm_demo.py` with a finite-difference JVP loss added. No code for the LADD/SD2.1 or SiD/SANA settings is in the repo. One distilled PixArt checkpoint is on the HF Hub. The README's example hyperparameters differ from the paper's Table 11.

### Cited Findings
- Repo metadata: public, not a fork, created 2026-05-17, last push 2026-08-26, MIT licence, 9 stars, 0 forks, 1 open issue. Description: "Code for 26ICML 'Restoring Noise Sensitivity in Text-to-Image Distillation via Geometric Alignment'" — [GitHub API repos/Hannah1102/GAD](https://api.github.com/repos/Hannah1102/GAD)
- Full file tree: `LICENSE`, `README.md`, `assets/teaser.png`, `assets/result.png`, `coco_1k.csv` (81 KB, validation prompts), `requirements.txt`, `train_gad_distillation.py` (82 KB, 1,739 lines). There are no configs, no eval scripts, no inference script, and no SD2/SANA code — [git tree](https://github.com/Hannah1102/GAD)
- Commit history (8 commits): initial commit 2026-05-17 (685f2de2); README and upload commits 2026-05-28; "Add files via upload" 2026-06-24 (5e7529bf, ca00809e); README update 2026-06-24 (237bf7e2); latest is f49dfd7f on 2026-08-26, "Add arXiv and Hugging Face badges to README" — [commits](https://github.com/Hannah1102/GAD/commits/main)
- The README now says: "The training implementation and a reproducible PixArt example are available in this repository". An earlier README said code and checkpoints were "coming soon". A HF staff member quotes that wording in issue #1 (opened 2026-06-02, "Release GAD distilled checkpoints on Hugging Face", still open, no replies) — [README](https://github.com/Hannah1102/GAD/blob/main/README.md), [issue #1](https://github.com/Hannah1102/GAD/issues/1)
- README prerequisites: a Diffusers-format `PixArt-alpha/PixArt-XL-2-512x512`, and prompts from JourneyDB `train/train_prompt.jsonl`. "Training is image-free: only text prompts are required." The validation prompts default to `coco_1k.csv` — [README](https://github.com/Hannah1102/GAD/blob/main/README.md)
- README example command: single GPU, `accelerate launch --mixed_precision=fp16`, `--train_batch_size 16`, `--gradient_checkpointing`, `--max_train_steps 10001`, `--learning_rate 2e-5`, `--cfg 4.5`, `--total_steps 900`, `--lr_scheduler cosine_with_restarts`, `--lr_warmup_steps 50`, `--use_huber`, `--use_separate`, `--lambda_nsp 1.0`, `--nsp_epsilon 1e-2`, `--checkpointing_steps 250` — [README](https://github.com/Hannah1102/GAD/blob/main/README.md)
- `requirements.txt` pins diffusers==0.35.2, transformers==4.57.1, accelerate==0.32.0, safetensors==0.7.0, numpy==1.26.4, datasets==4.4.1, open_clip_torch==3.3.0, lpips==0.1.4 and others. torch and torchvision are installed separately and **are not pinned** — [requirements.txt](https://github.com/Hannah1102/GAD/blob/main/requirements.txt)
- What the script does (read directly from the source):
  - Its docstring says "Training script for TDM PixArt variant", and its default `--output_dir` is "TDM-pixart". It carries an Apache-2.0 HuggingFace header.
  - It loads `T5EncoderModel` plus a trainable PixArt `Transformer2DModel` student and a trainable "fake score" copy (`unet_fake`).
  - The GAD term is a **finite-difference** JVP. It computes `dt_cond = (t_pert_cond - sd_latents)/nsp_epsilon` and `dfake`/`ds` the same way. The student target is `ds.detach() + (dt_cond - dfake) + (cfg-1)(dt_cond - dt_uncond)`, and the loss is `loss_instruct + lambda_nsp * loss_nsp`.
  - Validation generates with `steps=4`.
  - Other GAD arguments: `--nsp_alpha_power` (2.0), `--nsp_alpha_min` (0.1), `--use_nsp_timestep_weighting`.
  — [train_gad_distillation.py](https://github.com/Hannah1102/GAD/blob/main/train_gad_distillation.py)
- The script's VAE default is `madebyollin/taesdxl` (`AutoencoderTiny`). TDM's demo uses `madebyollin/taesd`. In the GAD script the VAE is only used to decode validation and log images; it is not used in the loss — [train_gad_distillation.py](https://github.com/Hannah1102/GAD/blob/main/train_gad_distillation.py), [train_tdm_demo.py](https://github.com/Luo-Yihong/TDM/blob/main/train_tdm_demo.py)
- The prompt loader accepts a JSON array of strings, or JSONL with a `text`, `prompt` or `caption` key, or raw text lines — [train_gad_distillation.py L1135–1180](https://github.com/Hannah1102/GAD/blob/main/train_gad_distillation.py)
- Paper Table 11 (PixArt-α) lists: LR 4e-6, **2K** total iterations, batch **64 per GPU**, FP16, h=0.01, λ=1.0, AdamW (0.9, 0.999). Table 11 for SD2.1 lists LR 1e-6, 100K iterations, batch 64, BF16, h=1e-4. For SANA it lists LR 5e-6, 5K iterations, batch 8, BF16, h=0.01 — [arXiv HTML 2606.01651v1, App. D](https://arxiv.org/html/2606.01651v1)
- Paper Table 10, at 512²: TDM(PixArt-α) baseline 4.38 s/iter and 31.44 GB peak, rising to 5.97 s/iter (+36%) and 32.61 GB with GAD. LADD(SD2.1) goes from 20.89 to 33.77 s and from 47.45 to 69.67 GB. SiD(SANA) goes from 48.34 to 80.49 s and from 34.08 to 40.31 GB. Hardware was A800 80GB for LADD and "NVIDIA RTX 4090 (48GB)" for TDM and SiD — [arXiv HTML App. B](https://arxiv.org/html/2606.01651v1)
- Baselines per the paper:
  - SD2.1/LADD: retrained "utilizing the publicly available Nitro-1 codebase".
  - PixArt-α/TDM: retrained with "the official TDM codebase" (github.com/Luo-Yihong/TDM).
  - SANA/SiD: retrained with "the official SiD codebase" (github.com/apple/ml-sid-dit).
  - Off-the-shelf comparison checkpoints: PixArt-LCM-XL-2-1024-MS, PixArt-Alpha-DMD-XL-2-512x512, jasperai/flash-pixart, Luo-Yihong/yoso_pixart512, stabilityai/sd-turbo, SwiftBrush/v2, h1t/TCD-SD21-base-LoRA.
  — [arXiv HTML App. C](https://arxiv.org/html/2606.01651v1)
- Paper Table 3 (PixArt-α): teacher at 20 steps scores 33.41 / 22.2922. TDM at 4 steps scores 33.43 / 22.1007. TDM+GAD at 4 steps scores 33.52 / 22.2704. The columns are CLIP Score / PickScore. The arXiv paper licence is CC BY-NC-ND 4.0 — [arXiv HTML](https://arxiv.org/html/2606.01651v1)

### Inferences
- The released script is the TDM PixArt demo with GAD added. In effect it is the official code for exactly the TDM/PixArt-α setting we care about.
- The README command (1 GPU, batch 16, 10k steps, LR 2e-5) is **not** the paper's configuration (batch 64/GPU, 2K iterations, LR 4e-6, GPU count unstated). It looks like TDM's demo defaults. To reproduce the paper's numbers we would have to choose a config ourselves and record the discrepancy.
- 31–33 GB peak at batch 64 on a "48GB 4090" (most likely a modified 4090) suggests one 40/48/80 GB GPU per process is enough for PixArt-α TDM+GAD. Note that the T5-XXL encoder is held on the GPU in fp16.
- The repo has no fixed seed, no eval pipeline (FID/seed-identifiability/layout control), and no pinned torch version, so bitwise reproduction is not supported.

### Gaps
- Number of GPUs and total wall-clock used for the paper's PixArt run: not stated in the sections I extracted.
- Whether the HF checkpoint was trained with the README config or the Table 11 config: not documented.
- I did not run the script, so whether it works end to end with the pinned versions is unverified. diffusers 0.35.2 together with accelerate 0.32.0 is an unusual pairing.

## Released GAD checkpoints and other repos by the authors

### Takeaway
One checkpoint exists: `Hannah1102/GAD-PixArt-XL-2-512x512`, the GAD+TDM PixArt transformer, 4-step. It has no SD2 or SANA checkpoints and no TDM-only baseline checkpoint. No other GAD-related repo or fork by the authors was found.

### Cited Findings
- HF model `Hannah1102/GAD-PixArt-XL-2-512x512`: created 2026-08-26, licence openrail++, base model PixArt-alpha/PixArt-XL-2-512x512. Files: `config.json` and `diffusion_pytorch_model.safetensors` (2,443,492,488 bytes, about 2.4 GB, transformer only). 15 downloads at check time — [HF API](https://huggingface.co/api/models/Hannah1102/GAD-PixArt-XL-2-512x512), [model card](https://huggingface.co/Hannah1102/GAD-PixArt-XL-2-512x512)
- The model card's usage loads `Transformer2DModel.from_pretrained(gad_model)` into `PixArtAlphaPipeline.from_pretrained("PixArt-alpha/PixArt-XL-2-512x512")` and calls it with `num_inference_steps=4`, `guidance_scale=0.0`, bf16. The tokenizer, T5, VAE and scheduler all come from the base repo — [model card](https://huggingface.co/Hannah1102/GAD-PixArt-XL-2-512x512)
- That is the only HF model under author `Hannah1102` — [HF API models?author=Hannah1102](https://huggingface.co/api/models?author=Hannah1102)
- User Hannah1102's other GitHub repos (BackdoorBox fork, IBI-attacks, Orion_bd, ROBIN, zotero-arxiv-daily fork) are unrelated to GAD — [GitHub API users/Hannah1102/repos](https://api.github.com/users/Hannah1102/repos)
- A GitHub repo search for "geometry-aware distillation noise sensitivity" returned no other repos — [GitHub search API](https://api.github.com/search/repositories?q=geometry-aware+distillation+noise+sensitivity)
- Authors: Huayang Huang, Ruoyu Wang, Jinhui Zhao, Yu Wu (Wuhan Univ.); Wei Deng, Daiguo Zhou, Jian Luan (Xiaomi MiLM Plus); Ye Zhu (LIX, École Polytechnique). Published as ICML 2026 — [arXiv](https://arxiv.org/abs/2606.01651)

### Inferences
- To get a matched TDM-only baseline we must retrain TDM ourselves (the same script with `--lambda_nsp 0`, or the official TDM demo). No public TDM-PixArt checkpoint exists (see the next section).

### Gaps
- I found no Google Drive links. The README and model card list none.

## TDM codebase: repo, licence, PixArt scripts, checkpoints, GPU needs, dependencies

### Takeaway
The official repo is github.com/Luo-Yihong/TDM (ICCV 2025). It contains a single compact PixArt-α-512 training demo (`train_tdm_demo.py`) and **no LICENSE file**. **No TDM PixArt-α student checkpoint is released.** Released TDM weights cover only SD3, SD3.5-M, Dreamshaper-v7 and CogVideoX-2B, all as LoRAs.

### Cited Findings
- Repo `Luo-Yihong/TDM`: created 2025-02-06, last push 2026-03-16, 107 stars. The API reports no licence (`license: null`), and the tree has no LICENSE file. Files: README.md, requirements.txt, train_tdm_demo.py (60.7 KB), assets/ — [GitHub API](https://api.github.com/repos/Luo-Yihong/TDM)
- `train_tdm_demo.py` was created 2025-07-14 and last changed 2025-12-09 (2f9c3cea, "Add files via upload"; the earlier code change was df1a081b on 2025-11-03). The README news item reads "(2025/07) We release the most compact demo of training TDM on PixArt-512" — [commits](https://github.com/Luo-Yihong/TDM/commits/main), [README](https://github.com/Luo-Yihong/TDM)
- README training command: `accelerate launch --num_processes=2 --mixed_precision=fp16 train_tdm_demo.py ... --max_train_steps=10001 --learning_rate=2e-05 --enable_xformers_memory_efficient_attention --use_8bit_adam --cfg 4.5 --total_steps 900 --lr_scheduler cosine_with_restarts --lr_warmup_steps 50 --use_huber --use_separate`. The batch size is left as `$bsz` — [README](https://github.com/Luo-Yihong/TDM)
- The README claims TDM distills PixArt-α to 4 NFE "in a data-free way with merely 500 training iterations and 2 A800 hours". It says training "is image-free, we just need prompts", for example from JourneyDB — [README](https://github.com/Luo-Yihong/TDM)
- TDM `requirements.txt`: torch==2.2.0, torchvision==0.17.0, diffusers==0.33.1, transformers==4.49.0, accelerate==1.1.1, peft==0.11.1, bitsandbytes==0.43.3, xformers==0.0.24, datasets==2.16.1, huggingface_hub==0.33.0, numpy==2.3.5. These differ from GAD's pins — [requirements.txt](https://github.com/Luo-Yihong/TDM/blob/main/requirements.txt)
- Released TDM models by Luo-Yihong on HF: TDM (Apache-2.0 card; contains `tdm_sd3_lora.safetensors`, `tdm_cogvideo_lora.safetensors`, `tdm_dreamshaper.pt`), TDM_sd3_lora, TDM_sd3-5_lora, TDM_dreamshaper_LoRA, TDM_CogVideoX-2B_LoRA, and TDM-R1. **None is a PixArt model.** The PixArt checkpoints under this author are YOSO (`yoso_pixart512`, `yoso_pixart1024`) — [HF API author=Luo-Yihong](https://huggingface.co/api/models?author=Luo-Yihong), [HF Luo-Yihong/TDM](https://huggingface.co/Luo-Yihong/TDM)
- HF searches for "TDM pixart" and "tdm_pixart" returned nothing — [HF API search](https://huggingface.co/api/models?search=tdm_pixart)
- TDM paper: arXiv 2503.06674 (submitted 2025-03-09). It reports distilling PixArt-α into a 4-step generator that beats its teacher in user preference — [arXiv](https://arxiv.org/abs/2503.06674)
- In the GAD script, `diff` against `train_tdm_demo.py` gives 728 changed lines. Both default to `PixArt-alpha/PixArt-XL-2-512x512`, and both have `--total_steps` default 800 and `--cfg` default 2 — local diff of the two raw files ([TDM](https://raw.githubusercontent.com/Luo-Yihong/TDM/main/train_tdm_demo.py), [GAD](https://raw.githubusercontent.com/Hannah1102/GAD/main/train_gad_distillation.py))

### Inferences
- With no licence file, the TDM code is "all rights reserved" by default. GAD's MIT-licensed script is derived from it, so licence provenance is murky. Record this; it is low risk for academic use.
- The documented GPU requirement is only "2 A800 hours / 500 iters" with 2 processes. GAD's Table 10 measures about 31 GB peak per GPU for TDM PixArt at 512².

### Gaps
- The official TDM repo states no per-GPU memory figure or batch size for PixArt.

## PixArt-α teacher weights, licence, size, and T5 requirement

### Takeaway
The teacher is `PixArt-alpha/PixArt-XL-2-512x512`: not gated, CreativeML OpenRAIL++-M (`openrail++`), with a 2.45 GB transformer. It **requires a T5-v1.1-XXL encoder** bundled in the repo, which is about 19 GB in fp32 or about 9.5 GB in fp16 on disk. The VAE is 335 MB (fp32) or 167 MB (fp16).

### Cited Findings
- `PixArt-alpha/PixArt-XL-2-512x512`: gated=False, licence openrail++, last modified 2023-11-06. File sizes:
  - `transformer/diffusion_pytorch_model.safetensors`: 2,445,458,680 B
  - text_encoder fp32 shards: 4 files, 4.99 + 5.00 + 4.87 + 4.19 GB ≈ 19.0 GB
  - text_encoder fp16 shards: 2 files, 4.99 + 4.53 GB ≈ 9.5 GB
  - VAE: 334.6 MB fp32, 167.3 MB fp16
  — [HF API](https://huggingface.co/api/models/PixArt-alpha/PixArt-XL-2-512x512?blobs=true)
- The 1024px variant, `PixArt-alpha/PixArt-XL-2-1024-MS`, is also openrail++ and not gated. Its transformer is 2.45 GB and its T5 is about 19 GB (2 shards) — [HF API](https://huggingface.co/api/models/PixArt-alpha/PixArt-XL-2-1024-MS?blobs=true)
- The standalone T5 references are `DeepFloyd/t5-v1_1-xxl` (no licence in card, about 19 GB of .bin) and `google/t5-v1_1-xxl` (Apache-2.0, 44.5 GB single .bin) — [HF API DeepFloyd](https://huggingface.co/api/models/DeepFloyd/t5-v1_1-xxl), [HF API google](https://huggingface.co/api/models/google/t5-v1_1-xxl)
- The original PixArt-α code repo is `PixArt-alpha/PixArt-alpha` (Apache-2.0) — [GitHub API](https://api.github.com/repos/PixArt-alpha/PixArt-alpha)
- PixArt-α paper: arXiv 2310.00426 — [arXiv](https://arxiv.org/abs/2310.00426)
- The GAD script loads `T5EncoderModel` from the pipeline's `text_encoder` subfolder, uses `--max_sequence_length` 120, and moves the text encoder to the accelerator device — [train_gad_distillation.py](https://github.com/Hannah1102/GAD/blob/main/train_gad_distillation.py)
- `madebyollin/taesdxl` (the VAE default in the GAD script) is MIT-licensed — [HF API](https://huggingface.co/api/models/madebyollin/taesdxl)

### Inferences
- In GPU memory, T5-XXL fp16 takes about 9.5 GB for weights alone. That matches the on-disk fp16 size and is the main fixed memory cost beyond the about 0.6B-parameter transformer copies (student, fake score, teacher). Precomputing T5 embeddings offline would free it, but the released script does not do that.
- The teacher download is about 12 GB if we fetch only fp16 T5 and transformer weights (for example with `allow_patterns`), or about 22 GB for everything.

### Gaps
- I did not measure runtime T5 activation memory.

## SiD/SANA and LADD code availability

### Takeaway
SiD for SANA is public at apple-aiml-research/ml-sid-dit, under the Apple sample-code licence. It says 8×80GB A100/H100 GPUs are needed. **There is no official LADD code from Stability AI.** GAD used AMD's Apache-2.0 re-implementation, Nitro-1. NVlabs/Sana does ship an sCM+LADD training script for SANA-Sprint. GAD released no code for either setting.

### Cited Findings
- `apple/ml-sid-dit` now redirects to `apple-aiml-research/ml-sid-dit` (created 2025-10-29, last push 2026-09-11). GitHub reports its licence as NOASSERTION; the LICENSE begins "Copyright (C) 2025 Apple Inc. ... This Apple software is supplied to you by Apple...". Its README lists SANA (Rectified Flow and TrigFlow; 0.6B and 1.6B) and says models train "on a single node with 8×80GB A100 or H100 GPUs". It is data-free, with prompts from midjourney-v6-llava — [GitHub API](https://api.github.com/repos/apple-aiml-research/ml-sid-dit), [README](https://github.com/apple-aiml-research/ml-sid-dit)
- The SiD-LSG README says the improved features are in sid-dit and that SiD-DiT distilled checkpoints for SANA, SD3, SD3.5 and FLUX are on HF — [SiD-LSG README](https://github.com/mingyuanzhou/SiD-LSG)
- Other SiD repos: `mingyuanzhou/SiD` (Apache-2.0) and `mingyuanzhou/SiD-LSG` (Apache-2.0) — [GitHub API](https://api.github.com/repos/mingyuanzhou/SiD-LSG)
- Few-step SiD paper: arXiv 2505.12674 — [arXiv](https://arxiv.org/abs/2505.12674)
- LADD paper (arXiv 2403.12015, Sauer et al.) describes SD3-Turbo; the abstract announces no code — [arXiv](https://arxiv.org/abs/2403.12015)
- GitHub search for LADD finds `AMD-AGI/Nitro-1`, "a working re-implementation of Latent Adversarial Diffusion Distillation by AMD": Apache-2.0, 127 stars, last push 2026-06-04. The other hits are small personal or student projects. No Stability AI repo was found — [GitHub search](https://api.github.com/search/repositories?q=latent+adversarial+diffusion+distillation), [Nitro-1](https://github.com/AMD-AGI/Nitro-1)
- The GAD paper says its SD2.1 LADD runs used the Nitro-1 codebase — [arXiv HTML App. C.1](https://arxiv.org/html/2606.01651v1)
- NVlabs/Sana (Apache-2.0, pushed 2026-10-12) contains `train_scripts/train_scm_ladd.py`, `diffusion/model/nets/sana_ladd.py` and SANA-Sprint sCM+LADD configs — [GitHub tree](https://github.com/NVlabs/Sana)

### Inferences
- Of GAD's three settings, PixArt-α/TDM is by far the cheapest to reproduce. Per the paper it takes about 32 GB per GPU and 2K iterations, and it is the only one with released GAD code and weights.

### Gaps
- I did not verify whether Nitro-1 targets SD2.1 specifically.
- I did not enumerate the exact SiD-DiT SANA checkpoint IDs on HF.

## Training data used by TDM for PixArt-α and how to obtain it

### Takeaway
Training is data-free / image-free: it uses only text prompts, by default from JourneyDB. JourneyDB is a **gated** HF dataset. You must accept its Terms of Usage with a name and affiliation. The HF repo ships `data/train/train_anno*.jsonl.tgz` and not the `train_prompt.jsonl` file the script defaults to, so we have to build that prompt file ourselves.

### Cited Findings
- TDM README: "The training of TDM is image-free, we just need prompts. You may obtain prompts from open-source datasets, such as JourneyDB" — [TDM README](https://github.com/Luo-Yihong/TDM)
- GAD README: prompt data at `JourneyDB/train/train_prompt.jsonl` "(or another file supplied with `--train_prompt_file`)". "Training is image-free: only text prompts are required." — [GAD README](https://github.com/Hannah1102/GAD)
- The HF dataset `JourneyDB/JourneyDB` is gated ("auto"). The gate requires agreeing to the [Terms of Usage](https://journeydb.github.io/assets/Terms_of_Usage.html) and giving first name, last name and affiliation. Training annotation files include `data/train/train_anno.jsonl.tgz` and `data/train/train_anno_realease_repath.jsonl.tgz` — [HF API](https://huggingface.co/api/datasets/JourneyDB/JourneyDB)
- The JourneyDB GitHub repo (`JourneyDB/JourneyDB`) has no licence in API metadata and was last pushed 2025-11-14 — [GitHub API](https://api.github.com/repos/JourneyDB/JourneyDB)
- The GAD loader's docstring says its `train_prompt.jsonl` "is actually a JSON array of raw prompt strings (NOT true JSONL)". JSONL with a `prompt`, `text` or `caption` key also works — [train_gad_distillation.py](https://github.com/Hannah1102/GAD/blob/main/train_gad_distillation.py)
- Validation and eval: the repo includes `coco_1k.csv`. The paper's diagnostics use 128 COCO prompts, layout control uses 800 COCO prompts with boxes, and FID uses MS-COCO 30K — [arXiv HTML](https://arxiv.org/html/2606.01651v1)

### Inferences
- We can build `train_prompt.jsonl` by extracting the `prompt` field from the JourneyDB train annotations. Any prompt list works mechanically, but a different prompt source is a deviation that must be recorded.

### Gaps
- Number and subset of JourneyDB prompts used by TDM/GAD: not documented.
- I have not confirmed the field name inside `train_anno_realease_repath.jsonl` (the tarball was not downloaded, since the dataset is gated).
