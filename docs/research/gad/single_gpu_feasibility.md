# Single-GPU Feasibility: PixArt-α + TDM Distillation, with and without GAD (arXiv 2606.01651)

Scope: whether the PixArt-α + TDM setting reported in GAD can be reproduced on one GPU, either a 48 GB card (L40S, A40, RTX A6000) or an A100-80G. Constraints are 12 h batch jobs that can resume, and small per-step batches with no data parallelism. Research date: 2026-10-15. **Every quantity labelled "estimate" or "inference" is my own derivation, not a published number.**

## Q1. Reported TDM/GAD training setup for PixArt-α at 512px, and what fits on one 48 GB card

### Takeaway
GAD's own Table 10 reports a **peak memory of 31.44 GB for the TDM baseline and 32.61 GB with GAD**, at a **per-GPU batch of 64**, measured on an "RTX 4090 (48GB)". Per GPU, the reported configuration therefore already fits on a single 48 GB card without accumulation or offloading. The open risk is not memory but the unreported GPU count: if GAD used N GPUs, the paper's global batch is 64·N, and a single GPU reproduces only 1/N of it.

### Cited Findings
- GAD Table 10 (512×512): TDM (PixArt-α) on **NVIDIA RTX 4090 (48GB)** runs at **4.38 → 5.97 s/iter (+36.30%)**, with **peak memory 31.44 → 32.61 GB (+3.72%)**. For comparison, LADD (SD2.1) on an A800-80GB is 20.89 → 33.77 s/iter with 47.45 → 69.67 GB, and SiD (SANA) on an RTX 4090 48GB is 48.34 → 80.49 s/iter with 34.08 → 40.31 GB. — [GAD, arXiv 2606.01651 (HTML, appendix)](https://arxiv.org/html/2606.01651)
- GAD Table 11, PixArt-α column: **LR 4×10⁻⁶, 2K total iterations, batch size 64 per GPU, FP16, h = 0.01, λ = 1.0**, AdamW with β1 = 0.9 and β2 = 0.999. **The GPU count is not stated.** — [GAD HTML](https://arxiv.org/html/2606.01651)
- GAD computes the JVP with a **finite difference** (z′ = z + h·v, v ~ N(0, I), stop-gradient on the teacher response). It costs **one extra forward pass**, and the perturbed pass "reuses the cached conditions and latents from the primary forward pass." The authors chose this over forward-mode autodiff, which they describe as "memory-intensive." All ablations ran for 2k steps. — [GAD HTML](https://arxiv.org/html/2606.01651)
- The original TDM paper (PixArt-α, 4-step) reports **batch size 32, about 500 iterations, and "2 A800 hours"**. It uses constant LRs of 2e-6 (generator) and 2e-5 (fake score), AdamW with β1 = 0 and β2 = 0.999, grad clipping at 1.0, and CFG 3.5. It gives no GPU count and no COCO FID for PixArt; it reports Aesthetic, HPS v2.1 and CLIP instead. — [TDM, arXiv 2503.06674](https://arxiv.org/html/2503.06674)
- The official TDM README demo command uses `--num_processes=2`, fp16 mixed precision, `--use_8bit_adam`, gradient checkpointing, xformers, `--max_train_steps=10001`, LR 2e-5, cosine_with_restarts and CFG 4.5. The README also describes PixArt-α TDM as trained "data-free with merely 500 training iterations and 2 A800 hours." — [TDM GitHub](https://github.com/Luo-Yihong/TDM)
- `train_tdm_demo.py` defaults to `PixArt-alpha/PixArt-XL-2-512x512`, `--train_batch_size` 16 per device, generator LR = `learning_rate/5`, betas (0, 0.95), and a constant LR with 500 warmup steps. Optional `bnb.optim.AdamW8bit` is supported. **The T5 text encoder is loaded in fp16 and run live on each batch, not precomputed.** The VAE is `madebyollin/taesd` (Tiny AE) and is used only for visualization, because training is data-free in latent space. — [train_tdm_demo.py](https://raw.githubusercontent.com/Luo-Yihong/TDM/main/train_tdm_demo.py)
- PixArt-XL-2-512x512 is listed as "0.6B params" and uses the frozen T5 encoder DeepFloyd t5-v1_1-xxl. Its license is CreativeML Open RAIL++-M, "intended for research purposes only." — [HF model card](https://huggingface.co/PixArt-alpha/PixArt-XL-2-512x512)

### Hyperparameter discrepancies to resolve before an E-spec
| Source | Batch | Iters | Gen LR | Fake LR | Adam betas | CFG |
|---|---|---|---|---|---|---|
| TDM paper | 32 | ~500 | 2e-6 | 2e-5 | (0, 0.999) | 3.5 |
| TDM demo script / README | 16/device × 2 procs | 10001 (README cmd) | 2e-5/5 → per arg | 1e-4 default | (0, 0.95) | 4.5 |
| GAD Table 11 | 64 per GPU (N unknown) | 2K | 4e-6 | not stated | (0.9, 0.999) | not stated |

Sources: [TDM paper](https://arxiv.org/html/2503.06674), [TDM GitHub](https://github.com/Luo-Yihong/TDM), [train_tdm_demo.py](https://raw.githubusercontent.com/Luo-Yihong/TDM/main/train_tdm_demo.py), [GAD HTML](https://arxiv.org/html/2606.01651).

### Inferences
- **The stock RTX 4090 has 24 GB** ([flopper.io lists "RTX 4090 24GB"](https://flopper.io/gpu/nvidia-geforce-rtx-4090-24gb)), so the "RTX 4090 (48GB)" in GAD is a memory-modified 4090. Compute per card should match a normal 4090, which is how I rescale it in Q4.
- **Memory headroom (inference):** a 48 GB L40S, A40 or A6000 has about 15 GB above GAD's reported 32.61 GB peak at batch 64. An A100-80G has about 47 GB. Batch 64 per step should therefore fit on every target card with GAD's settings. If an implementation without the authors' memory tricks peaks higher, the levers below apply in order.
- **Memory budget, my own arithmetic (estimate, assuming 0.6B per transformer):**
  - Student and fake score are both full trainable copies (not LoRA, per the script).
  - With fp32 master weights, fp32 grads and fp32 Adam (16 B/param), each costs about 9.6 GB, so 19.2 GB for the pair.
  - With 8-bit Adam (about 10 B/param), each costs about 6 GB, so 12 GB for the pair.
  - The frozen fp16 teacher adds about 1.2 GB.
  - The T5-XXL encoder in fp16 is the largest single frozen item, roughly 9–10 GB, assuming about 4.7B encoder parameters. I found no source for that count and it is not verified.
- **Memory levers (inference), in order:**
  1. **Precompute T5 embeddings.** This removes T5 from GPU memory entirely. TDM is data-free (prompts only), so a fixed prompt set can be embedded once.
  2. **8-bit AdamW**, which the script already supports.
  3. **Gradient checkpointing**, which the README already uses.
  4. **Lower the per-step batch to 32** (the TDM paper's value) before resorting to accumulation.
- GAD's ~3.7% memory overhead is small because the extra finite-difference pass goes through the student. The large overhead is time (+36%), not memory.
- **Hardware fit:** an A100-80G is comfortable at batch 64, or even batch 128 without accumulation. On 48 GB cards, batch 64 is expected to fit with fp16 autocast. **The A40 and A6000 (Ampere) support bf16 and fp16. GAD used FP16 for PixArt, so keep FP16 for faithfulness.**

### Gaps
- GAD does not report the GPU count for any experiment, so the global batch is unknown. **Ask the authors, or check the GAD repo (github.com/Hannah1102/GAD) launch scripts.** I did not fetch that repo in this pass.
- It is unknown whether GAD's 31.44 GB peak includes T5 kept on the GPU, and whether 8-bit Adam or gradient checkpointing was used.
- The fake-score learning rate and CFG scale GAD used for PixArt are not in Table 11.
- I found no official T5-XXL encoder parameter count in this pass.

## Q2. Models kept in memory and their sizes

### Takeaway
TDM keeps **three full PixArt transformers**: a frozen teacher, a trainable student, and a trainable fake-score model. It also keeps a frozen fp16 T5 encoder and a Tiny VAE. GAD adds no model, only one extra forward pass.

### Cited Findings
- `unet` (student) and `unet_fake` (fake score) are full `Transformer2DModel` copies loaded from the same checkpoint. Both are trainable, with separate optimizers (`optimizer`, `optimizer_d`). `unet_sd` is the frozen teacher. The PEFT/LoRA imports are never used. — [train_tdm_demo.py](https://raw.githubusercontent.com/Luo-Yihong/TDM/main/train_tdm_demo.py)
- TDM's Algorithm 1 initializes both the generator and the fake score from the teacher. — [TDM paper](https://arxiv.org/html/2503.06674)
- PixArt-XL-2: 0.6B params; T5 = DeepFloyd t5-v1_1-xxl (frozen). — [HF model card](https://huggingface.co/PixArt-alpha/PixArt-XL-2-512x512)
- The VAE used during training is `madebyollin/taesd`, for visualization only. — [train_tdm_demo.py](https://raw.githubusercontent.com/Luo-Yihong/TDM/main/train_tdm_demo.py)
- GAD "requires an extra forward pass," and only the student receives gradients. — [GAD HTML](https://arxiv.org/html/2606.01651)

### Inferences
- **Weights only, in fp16 (estimate):** 3 × 1.2 GB for the transformers plus about 9–10 GB for T5 (unverified size), for a total of about 13 GB. The optimizer state for the two trainable models is what dominates.
- **Checkpoint size per save (estimate):** 2 × (2.4 GB fp32 weights + 4.8 GB fp32 Adam) ≈ **14–15 GB**, or about 7–8 GB with 8-bit Adam. **The teacher is not saved because it is frozen.** Keep the last two checkpoints on SCC scratch storage (paths TBD).

### Gaps
- No public measurement separates the memory used by each component.

## Q3. Effect of smaller global batch (e.g. 64 → 4–16) on distillation quality

### Takeaway
No TDM, DMD2 or SiD paper I found ablates batch size for PixArt. Indirect evidence says smaller batches cost modest quality and some stability in DMD-style training, not catastrophic failure. **On the target hardware this question is largely moot: batch 64, or batch 32 (TDM's own value), should fit per step, so accumulation is unnecessary.**

### Cited Findings
- The TDM paper reports no batch-size ablation, and its own PixArt run uses batch 32. — [TDM paper](https://arxiv.org/html/2503.06674)
- RAPM: "PCM and DMD2 generally require many GPUs (e.g. ~8-64) and significant batchsizes (e.g. ~128-2048)." RAPM itself "provides effective single-GPU diffusion distillation training with a batchsize of 1" on SD1.5/SDXL. The search snippet also says PCM at batch 4 showed a fluctuating FID curve. — [RAPM, arXiv 2503.20744](https://arxiv.org/abs/2503.20744) (the FID-curve claim comes from the search snippet; I did not read the full text)
- SAP-DMD (SD3.5): raising the effective batch from 4 to 32 "generally improves preference-based metrics, although the gains are modest." The adversarial fine-tuning part benefits more, and the larger batch costs "more than eightfold" in training. — [arXiv 2609.29116](https://arxiv.org/pdf/2609.29116) (search-snippet level)
- Data-Forcing Distillation (video): batch 128 versus 16 gives VBench 0.9316 versus 0.9303. — [arXiv 2606.18478](https://arxiv.org/pdf/2606.18478) (search-snippet level)

### Inferences
- **Recommendation:**
  - **Match GAD's per-GPU batch of 64 natively.** Fall back to 32 only if the 48 GB card runs out of memory.
  - **Use accumulation only if the per-step batch drops below 32.** TDM alternates student and fake-score updates, so accumulation must be applied to both optimizers consistently. That makes the comparison less exact than the per-step equivalence would suggest.
- **Since the GPU count is unknown,** label results "per-GPU batch 64, 1 GPU", not "GAD reproduction at matched global batch."
- **GAD with versus without** should use the identical batch and seed set. The comparison stays internally valid even if the absolute numbers differ from the paper.

### Gaps
- There is no direct DMD2 or SiD batch ablation. I did not read the full SiD or DMD2 appendices in this pass.

## Q4. GPU throughput rescaling and wall-clock estimates

### Takeaway
On the reference 4090-class card, 2K iterations take about **2.4 h (TDM)** and **3.3 h (TDM+GAD)**. On any of the target GPUs, **a full 2K-iteration run fits inside a single 12 h job** (estimate). Checkpoint/resume is still needed for preemption safety, not because the run spans multiple jobs.

### Cited Findings
- Lambda PyTorch fp16 training throughput, BERT-large SQuAD (samples/s): **RTX 4090 = 93; RTX A6000 = 68; A100 80GB PCIe = 140; A100 80GB SXM4 = 152**. Transformer-XL large: 4090 = 14509; A6000 = 11126; A100 PCIe = 17082; A100 SXM = 17918. The CSV has no L40S or A40 rows. — [Lambda deeplearning-benchmark, pytorch-train-throughput-fp16.csv](https://github.com/lambdal/deeplearning-benchmark/blob/master/pytorch/pytorch-train-throughput-fp16.csv)
- RTX 4090: 165.2 dense BF16/FP16 TFLOPS with FP32 accumulate (330.4 with sparsity). — [flopper.io RTX 4090 spec](https://flopper.io/gpu/nvidia-geforce-rtx-4090-24gb)
- L40S: BF16 Tensor 362.05 TFLOPS dense (733 with sparsity). — [Lenovo Press LP1812](https://lenovopress.lenovo.com/LP1812); [PNY L40S datasheet](https://www.pny.com/File%20Library/Company/Support/Product%20Brochures/NVIDIA%20Data%20Center%20GPUs/l40s-datasheet.pdf)
- L40S memory bandwidth is 864 GB/s, versus 2039 GB/s for the A100 80GB SXM. NVIDIA's Robert_Crovella says "L40s gets into the ballpark (0.8x to 1.2x) of A100 performance only for specific workloads." One user measured the L40S at about 80% of RTX 6000 Ada speed. — [NVIDIA forum thread](https://forums.developer.nvidia.com/t/no-speedup-on-l40s-wrt-rtx6000-ada/288098)
- An older Lambda post (TF32/FP32 era) says the A100 is 58% faster than the A6000 on language-model training. — via [Lambda A6000 benchmarks](https://lambdalabs.com/blog/nvidia-rtx-a6000-benchmarks) (search-snippet level)

### Wall-clock table (ESTIMATES)
Scale factors come from Lambda BERT-large fp16 throughput relative to the 4090 (= 1.00). L40S and A40 have no Lambda rows, so their factors are judgment ranges.

| GPU | Speed vs 4090 | TDM 2K iter | TDM+GAD 2K iter | Basis |
|---|---|---|---|---|
| RTX 4090 48GB (GAD ref) | 1.00 | 2.4 h | 3.3 h | GAD Table 10 (4.38 / 5.97 s/iter) |
| RTX A6000 48GB | 0.73 | 3.3 h | 4.5 h | Lambda 68/93 |
| A40 48GB | ~0.6–0.73 (judgment) | 3.3–4.0 h | 4.5–5.5 h | Same GA102 class as A6000. Lower clocks/bandwidth are assumed, not sourced. |
| L40S 48GB | ~0.9–1.5 (judgment) | 1.6–2.7 h | 2.2–3.7 h | 2.2× 4090 peak tensor rate but lower bandwidth; forum says ~0.8–1.2× A100 |
| A100 80GB PCIe | 1.51 | 1.6 h | 2.2 h | Lambda 140/93 |
| A100 80GB SXM4 | 1.63 | 1.5 h | 2.0 h | Lambda 152/93 |

### Inferences
- **Experiment budget (estimate):** 2 conditions (±GAD) × 3 seeds × ≤5.5 h on the worst card (A40) ≈ **≤33 GPU-h** of training. That drops to about 13 GPU-h on an A100.
- **The 4.38 s/iter figure does not transfer directly** if per-step batch or precision changes. Time scales roughly linearly with batch at this size. A batch-32 fallback roughly halves the time per iteration but uses half the samples.
- **Checkpointing:** save atomically every 250 iterations, which is about 15–25 min on the slowest card. Save:
  - student and fake-score weights;
  - both optimizer states and the LR-scheduler state;
  - the step counter;
  - torch, CUDA, numpy and python RNG states;
  - the prompt-sampler position;
  - the resolved config and input hashes.
- Resume should validate the config hash, per AGENTS.md. With 2K iterations a run rarely spans two jobs, but scheduler preemption or failure makes resume necessary anyway.

### Gaps
- No published bf16/fp16 transformer training benchmark puts the L40S and A40 in the same table as the 4090. The L40S and A40 rows are judgment ranges.
- **Recommendation: run a 20-iteration timing smoke job on the actual SCC card** before registering the budget.
- I did not obtain the A40 or A6000 datasheet BF16 TFLOPS in this pass.

## Q5. Evaluation cost: MS-COCO 30K FID, 4-step student vs 20-step teacher

### Takeaway
GAD evaluates zero-shot FID against COCO-30k and also "FID vs. Teacher". The student needs about 120K transformer forwards. The teacher, with CFG, needs about 1.2M (10× more). **Estimate: about 1–1.5 h for the student set and about 5–10 h for the teacher set on one GPU.** The teacher set is generated once and reused across all student runs.

### Cited Findings
- GAD reports "FID vs. COCO-30k" and "FID vs. Teacher". It uses a PixArt-α teacher at 20 steps and a TDM student at 4 steps, plus 1000 COCO prompts for CLIP/PickScore and 1k COCO prompts for ablations. Online ablation metrics use 50 prompts × 4 images. — [GAD HTML](https://arxiv.org/html/2606.01651)
- The PixArt model card says torch.compile gives 20–30% faster inference with torch ≥2.0. — [HF model card](https://huggingface.co/PixArt-alpha/PixArt-XL-2-512x512)

### Inferences (ESTIMATES, not measured)
- **NFE count:** the student (CFG distilled in) needs 30K × 4 = 120K forwards. The teacher needs 30K × 20 steps × 2 (CFG) = 1.2M forwards.
- **Cost per forward (rough):** at 512px the 64×64 latent with patch 2 gives 1024 tokens. That is about 2 × 0.6e9 × 1024 ≈ 1.2 TFLOP, plus attention, so roughly 1.4 TFLOP per image-forward.
- **Throughput (rough):** at about 40% utilization of a 4090-class card (165 TF), throughput is about 45–50 forwards/s. **This is a back-of-envelope figure. Measure it.**
- **Resulting times:**
  - Student transformer: about 45 min.
  - Teacher transformer: about 7 h on a 4090-class card, about 10 h on an A6000/A40, and about 4–5 h on an A100.
  - Add the full SD VAE decode for 30K images and the T5 encodes (30K prompts, once).
- **Teacher eval:** the teacher set **may need two 12 h jobs on an A40**. Shard by prompt index and make generation resumable at the image level, skipping files that already exist.
- **Cheaper protocol for development:** use FID-5K or 10K and the 1K-prompt CLIP/PickScore set. Run COCO-30K only on final checkpoints.

### Gaps
- I found no published PixArt-α 512px inference throughput (images/s) for any of the target GPUs.
- GAD's exact COCO-30K prompt list and FID implementation (clean-fid or torch-fidelity, resize policy) were not found in the main text I read. Check the repo.

## Q6. Prior work on guidance inside few-step or distilled students (brief)

### Takeaway
There is little prior work on applying gradient guidance (layout/attention, reward) at the intermediate timesteps a few-step student skips. The closest work either trains the control into the student or controls it through the initial noise. GAD itself evaluates noise-driven layout control (800 COCO prompts, AP/AP50) and NoiseQuery transfer on its students.

### Cited Findings
- GAD evaluates layout control on 800 COCO prompts (AP, AP50, CLIP) and NoiseQuery transfer on DrawBench. It argues that pointwise distillation flattens the student's sensitivity to initial noise. — [GAD HTML](https://arxiv.org/html/2606.01651); [abstract](https://arxiv.org/abs/2606.01651)
- Training-free layout control via cross-attention guidance (Chen, Laina, Vedaldi, WACV 2024): backward guidance beats forward guidance on SD1.5. It assumes a many-step sampler. — [arXiv 2304.03373](https://arxiv.org/pdf/2304.03373)
- Joint Distribution Matching adds ControlNet-style conditions to a one-step student without a conditional teacher, and is also applied to reward alignment. — [arXiv 2503.06652](https://arxiv.org/pdf/2503.06652)
- Flash-DMD scores noisy latents at any timestep with a reward model and finds that high-noise steps matter most for layout and diversity. — [arXiv 2511.20549](https://arxiv.org/pdf/2511.20549) (search-snippet level)
- SiD for text-to-image introduces Zero-CFG and Anti-CFG for few-step students. — [arXiv 2505.12674](https://arxiv.org/html/2505.12674v1) (search-snippet level)

### Inferences
- **No source found applies backward attention or reward guidance inside the skipped interval of a 4-step student,** which is the gap this project targets. The available alternatives are:
  - guide only at the 4 student timesteps (few update opportunities);
  - optimize the initial noise (the GAD/NoiseQuery route);
  - bake control in at training time (JDM).

### Gaps
- I did not search specifically for LCM, Turbo or Hyper-SD combined with layout/attention guidance. A targeted search for "layout guidance LCM" or "few-step attention guidance" is recommended before any novelty claim.
