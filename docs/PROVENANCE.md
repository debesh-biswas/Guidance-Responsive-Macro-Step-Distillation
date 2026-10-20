# PixArt-track provenance (M2)

Pins live in [m2.json](../configs/pixart/m2.json); this file records attribution and known licensing limitations. Large weights, data and external code are ignored. M2 has not produced a scientific result.

| Asset | Source / immutable revision | Licence / usage |
|---|---|---|
|GAD external code|[Hannah1102/GAD](https://github.com/Hannah1102/GAD/tree/f49dfd7f33eec1cbe107fa3e4929ca323632471c), f49dfd7f33eec1cbe107fa3e4929ca323632471c|Repository MIT; script retains Hugging Face Apache2 header; fetched into ignored third_party only|
|Derived TDM code|[Luo-Yihong/TDM](https://github.com/Luo-Yihong/TDM)|No licence file found in the reviewed upstream; unresolved derivation licence gap. No training-script vendoring|
|Teacher, tokenizer, T5 encoder, full VAE|[PixArt-alpha/PixArt-XL-2-512x512](https://huggingface.co/PixArt-alpha/PixArt-XL-2-512x512/tree/50f702106901db6d0f8b67eb88e814c56ded2692),50f702106901db6d0f8b67eb88e814c56ded2692|Model card openrail++; bundled components used under repository metadata, underlying T5/SD-VAE ancestry retained as upstream rather than relicensed here|
|Public GAD transformer|[Hannah1102/GAD-PixArt-XL-2-512x512](https://huggingface.co/Hannah1102/GAD-PixArt-XL-2-512x512/tree/97b64c99ed918e4edd0b15abc8decbd652501103),97b64c99ed918e4edd0b15abc8decbd652501103|Model card openrail++; full training config unavailable|
|Tiny training preview VAE|[madebyollin/taesdxl](https://huggingface.co/madebyollin/taesdxl/tree/b20258aaef75ef61e659c1e0f14f251cf0ad153e),b20258aaef75ef61e659c1e0f14f251cf0ad153e|Model card MIT; upstream training requires this dependency; final grids use teacher's full VAE|
|COCO2017 train/val captions and val instances|[Official downloads](https://cocodataset.org/#download), annotation ZIP and three source JSON SHA values in preparation manifest|Annotations CC BY4.0; [terms](https://cocodataset.org/#termsofuse). No images or test set; no JourneyDB|

Code trace: train_gad_distillation.py SHA256 e732f234d1602279c1f436d96fa0e3778611aef539833ff81b5534bf968b20d0. Runtime hashes actual downloaded model files and prompt manifests; revision names alone are not substituted for checksums. No publisher annotation checksum was available; local hashing provides reproducibility, not independent authentication of the first download.

## Papers

- GAD: *Restoring Initial Noise Sensitivity in Text-to-Image Distillation via Geometric Alignment*, [arXiv2606.01651](https://arxiv.org/abs/2606.01651). Method/config review in [DOC2](research/gad/README.md); do not infer GPU count or missing config fields from the paper.
- TDM: *Learning Few-Step Diffusion Models by Trajectory Distribution Matching*, [arXiv2503.06674](https://arxiv.org/abs/2503.06674); public code link above. M2 uses the GAD-derived four-step path, not an asserted reproduction of the original paper recipe.
- PixArt-α: *Fast Training of Diffusion Transformer for Photorealistic Text-to-Image Synthesis*, [arXiv2310.00426](https://arxiv.org/abs/2310.00426).
- COCO: *Microsoft COCO: Common Objects in Context*, [arXiv1405.0312](https://arxiv.org/abs/1405.0312).

## Software

[requirements-t2i.txt](../configs/pixart/requirements-t2i.txt) pins the direct environment; setup pins torch2.8.0/torchvision0.23.0 cu126 from the [official wheel matrix](https://pytorch.org/get-started/previous-versions/). The [full installed freeze](../experiments/M2-pixart-gad-setup/environment-freeze.txt) is committed; local build/pip-check logs remain in runs/ and library versions are embedded in run fingerprints. Standard dependency licences remain with their installed distributions: torch/torchvision BSD-style, diffusers/transformers/accelerate/datasets/huggingface_hub/safetensors/sentencepiece/pyarrow Apache2, NumPy/SciPy/pandas BSD, Pillow HPND, einops/PyYAML/protobuf/BeautifulSoup/bitsandbytes MIT/BSD as supplied, tqdm MIT/MPL, ftfy Apache2. This is an inventory, not a relicensing statement. No evaluation-model dependency is introduced in M2; detector and CLIP provenance belong to a separately approved E10 spec.

## E10 registered independent evaluators

The approved [E10 protocol](../experiments/E10-pixart-layout-headroom/spec.md) freezes RT-DETR, CLIP cosine and the explicitly named torchvision-feature KID variant. Revisions, licences, conversion caveats and weight-hash preparation requirements are in [E10 sources](../experiments/E10-pixart-layout-headroom/sources.md). The implementation reuses existing dependencies. E10 evaluator weights were subsequently prepared with user authorization; full hashes and a single synthetic CPU compatibility check of the actual evaluators are recorded in the [E10 preparation record](../experiments/E10-pixart-layout-headroom/preparation.json). No formal scientific evaluation or protected data access occurred during preparation.
