"""Pinned local PixArt and independent evaluator adapters; heavy imports are lazy."""

from __future__ import annotations

import ast
import gc
import hashlib
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from PIL import Image

from guidance_benchmark.pixart.layout.assets import label_map
from guidance_benchmark.pixart.layout.guidance import (
    Capture,
    box_mask,
    energy,
    sample_path,
)
from guidance_benchmark.pixart.layout.metrics import detection_csr
from guidance_benchmark.pixart.layout.protocol import Arm, token_indices


def reference_sampler() -> Any:
    """Compile only three hash-verified pure upstream sampler functions."""
    import torch
    from guidance_benchmark.pixart.assets import config, verify_checkout

    verify_checkout(config())
    source = Path("third_party/GAD/train_gad_distillation.py").read_text()
    names = {"generate_new", "predicted_origin", "extract_into_tensor"}
    tree = ast.parse(source)
    subset = ast.Module(
        body=[
            n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names
        ],
        type_ignores=[],
    )
    namespace = {"torch": torch}
    exec(compile(subset, "pinned-upstream-sampler", "exec"), namespace)
    return namespace["generate_new"]


def scheduler() -> Any:
    from diffusers import DDPMScheduler

    value = DDPMScheduler(
        beta_start=0.0001,
        beta_end=0.02,
        beta_schedule="linear",
        steps_offset=1,
        clip_sample=False,
        rescale_betas_zero_snr=False,
    )
    value.config.prediction_type = "epsilon"
    return value


def frozen(model: Any) -> Any:
    return model.eval().requires_grad_(False)


def text_inputs(
    teacher: str, rows: list[dict[str, Any]], device: str = "cuda"
) -> dict[tuple[str, str], Any]:
    """Match slow/fast IDs before retaining offsets; offload T5 before PixArt."""
    import torch
    from transformers import T5EncoderModel, T5Tokenizer, T5TokenizerFast

    slow = T5Tokenizer.from_pretrained(
        teacher, subfolder="tokenizer", legacy=True, local_files_only=True
    )
    fast = T5TokenizerFast.from_pretrained(
        teacher,
        subfolder="tokenizer",
        from_slow=True,
        legacy=True,
        local_files_only=True,
    )
    encoder = frozen(
        T5EncoderModel.from_pretrained(
            teacher,
            subfolder="text_encoder",
            torch_dtype=torch.float16,
            local_files_only=True,
        ).to(device)
    )
    result = {}
    for row in [dict(prompt="", category=""), *rows]:
        prompt = row["prompt"]
        cache_key = (prompt, row.get("category", ""))
        if cache_key in result:
            continue
        args = dict(
            padding="max_length", max_length=120, truncation=True, return_tensors="pt"
        )
        a = slow([prompt], **args)
        b = fast(
            [prompt],
            return_offsets_mapping=True,
            return_special_tokens_mask=True,
            **args,
        )
        equal = torch.equal(a.input_ids, b.input_ids) and torch.equal(
            a.attention_mask, b.attention_mask
        )
        # Any truncation invalidates guided rows, as registered; no prompt replacements.
        truncated = len(slow(prompt, truncation=False).input_ids) > 120
        indices = token_indices(
            prompt,
            row.get("category", ""),
            b.offset_mapping[0].tolist(),
            b.special_tokens_mask[0].tolist(),
            equal,
            truncated,
        )
        with torch.no_grad():
            embed = encoder(
                a.input_ids.to(device),
                attention_mask=a.attention_mask.to(device),
                return_dict=False,
            )[0].cpu()
        result[cache_key] = dict(
            embeddings=embed,
            mask=a.attention_mask.cpu(),
            tokens=indices,
            ids_equal=equal,
            truncated=truncated,
        )
    del encoder
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return result


class PixArtGenerator:
    def __init__(self, teacher: str, rows: list[dict[str, Any]]) -> None:
        import torch
        from diffusers import AutoencoderKL, Transformer2DModel

        self.text = text_inputs(teacher, rows)
        self.model = frozen(
            Transformer2DModel.from_pretrained(
                teacher,
                subfolder="transformer",
                torch_dtype=torch.float16,
                local_files_only=True,
            ).to("cuda")
        )
        self.vae = frozen(
            AutoencoderKL.from_pretrained(
                teacher,
                subfolder="vae",
                torch_dtype=torch.float16,
                local_files_only=True,
            ).to("cuda")
        )
        self.scheduler = scheduler()
        self.zero_checked = False
        if (
            len(self.model.transformer_blocks) != 28
            or self.model.config.patch_size != 2
            or self.model.config.sample_size != 64
        ):
            raise ValueError("registered PixArt architecture mismatch")
        # Validate all cross-attention blocks before starting any trajectory.
        with Capture(self.model, (0,), torch.ones((1, 120), device="cuda")):
            pass

    def generate(
        self, row: dict[str, Any], seed: int, arm: Arm
    ) -> tuple[np.ndarray, dict[str, Any]]:
        import torch

        torch.cuda.synchronize()
        start = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        text = self.text[row["prompt"], row["category"]]
        empty = self.text["", ""]
        embed = text["embeddings"].to("cuda")
        mask = text["mask"].to("cuda")
        uncond_embed = empty["embeddings"].to("cuda")
        uncond_mask = empty["mask"].to("cuda")
        noise = torch.randn(
            (1, 4, 64, 64),
            generator=torch.Generator(device="cuda").manual_seed(seed),
            device="cuda",
            dtype=torch.float16,
        )
        initial_sha = hashlib.sha256(noise.cpu().numpy().tobytes()).hexdigest()
        target = box_mask(row["box_xyxy_512"], device="cuda")
        tokens = text["tokens"]

        def predict(x: Any, t: int, emb: Any, attn_mask: Any) -> Any:
            return self.model(
                x,
                timestep=torch.full((1,), t, device=x.device, dtype=torch.long),
                encoder_hidden_states=emb,
                encoder_attention_mask=attn_mask,
                added_cond_kwargs={"resolution": None, "aspect_ratio": None},
                return_dict=False,
            )[0].chunk(2, dim=1)[0]

        def conditional(x: Any, t: int, observe: bool) -> tuple[Any, float | None]:
            if not observe:
                return predict(x, t, embed, mask), None
            with Capture(self.model, tokens, mask) as captured:
                eps = predict(x, t, embed, mask)
                fraction = float((1 - energy(captured.mass(), target)).detach())
            return eps, fraction

        def objective(x: Any, t: int) -> Any:
            with Capture(self.model, tokens, mask) as captured:
                predict(x, t, embed, mask)
                return energy(captured.mass(), target)

        torch.cuda.synchronize()
        denoise_start = time.perf_counter()
        latent, record = sample_path(
            noise,
            self.scheduler,
            conditional,
            lambda x, t: predict(x, t, uncond_embed, uncond_mask),
            objective,
            arm.times if tokens else (),
            arm.local_strength,
        )
        torch.cuda.synchronize()
        record["denoise_seconds"] = time.perf_counter() - denoise_start
        if not self.zero_checked:
            checked_at = time.perf_counter()
            with torch.no_grad():
                if arm.family == "unguided":
                    baseline = latent
                    extra = 40
                else:
                    baseline, _ = sample_path(
                        noise,
                        self.scheduler,
                        conditional,
                        lambda x, t: predict(x, t, uncond_embed, uncond_mask),
                        objective,
                        (),
                        0,
                    )
                    extra = 80
                expected = reference_sampler()(
                    self.model,
                    self.scheduler,
                    noise,
                    noise,
                    embed,
                    mask,
                    steps=20,
                    total_steps=900,
                    add_cfg=dict(
                        cfg=4.5,
                        uncond_attention_mask=uncond_mask,
                        uncond_prompt_embeds=uncond_embed,
                    ),
                )
                maximum = float((baseline - expected).abs().max())
                if not torch.allclose(baseline, expected, atol=1e-4, rtol=1e-3):
                    raise ValueError("teacher zero-guidance compatibility check failed")
            torch.cuda.synchronize()
            record["zero_guidance_validation"] = dict(
                max_abs_error=maximum,
                atol=1e-4,
                rtol=1e-3,
                extra_forwards=extra,
                seconds=time.perf_counter() - checked_at,
            )
            self.zero_checked = True
        with torch.no_grad():
            image = self.vae.decode(
                latent / self.vae.config.scaling_factor, return_dict=False
            )[0]
            if not torch.isfinite(image).all():
                from guidance_benchmark.pixart.layout.guidance import AlgorithmFailure

                raise AlgorithmFailure("nonfinite_decoded_image")
            pixels = (
                ((image[0].float().clamp(-1, 1) + 1) * 127.5)
                .round()
                .byte()
                .permute(1, 2, 0)
                .cpu()
                .numpy()
            )
        torch.cuda.synchronize()
        record.update(
            wall_seconds=time.perf_counter() - start,
            end_to_end_seconds=time.perf_counter()
            - start
            - record.get("zero_guidance_validation", {}).get("seconds", 0.0),
            peak_memory_bytes=torch.cuda.max_memory_allocated(),
            initial_noise_sha256=initial_sha,
            token_invalid=not bool(tokens),
            token_indices=list(tokens),
            ids_equal=text["ids_equal"],
            truncated=text["truncated"],
            cumulative_update_rms=sum(r["update_rms"] for r in record["interventions"]),
        )
        record["_latent"] = latent[0].float().cpu().numpy()
        return pixels, record


class ExternalEvaluator:
    def __init__(self, checked: dict[str, Any]) -> None:
        import torch
        from transformers import (
            AutoImageProcessor,
            RTDetrForObjectDetection,
            CLIPProcessor,
            CLIPModel,
        )
        from torchvision.models import inception_v3, Inception_V3_Weights

        models = checked["models"]
        self.mapping = label_map(Path(models["detector"]))
        self.detector_processor = AutoImageProcessor.from_pretrained(
            models["detector"], local_files_only=True, use_fast=False
        )
        self.detector = frozen(
            RTDetrForObjectDetection.from_pretrained(
                models["detector"], local_files_only=True
            )
            .float()
            .to("cuda")
        )
        self.clip_processor = CLIPProcessor.from_pretrained(
            models["clip"], local_files_only=True
        )
        self.clip = frozen(
            CLIPModel.from_pretrained(models["clip"], local_files_only=True)
            .float()
            .to("cuda")
        )
        self.inception = inception_v3(
            weights=None, aux_logits=True, transform_input=True, init_weights=False
        )
        self.inception.load_state_dict(
            torch.load(checked["inception"], map_location="cpu", weights_only=True)
        )
        self.inception = frozen(self.inception.float().to("cuda"))
        self.transforms = Inception_V3_Weights.IMAGENET1K_V1.transforms()
        self.feature: Any = None
        self.handle = self.inception.avgpool.register_forward_hook(self.capture)

    def capture(self, module: Any, inputs: Any, output: Any) -> None:
        self.feature = output.detach()

    def evaluate(
        self, image: np.ndarray, row: dict[str, Any]
    ) -> tuple[dict[str, Any], np.ndarray]:
        import torch

        pil = Image.fromarray(image).convert("RGB")
        if pil.size != (512, 512):
            raise ValueError("formal evaluator requires 512x512 RGB")
        with torch.no_grad():
            output = self.detector(
                **self.detector_processor(images=pil, return_tensors="pt").to("cuda")
            )
            detection = self.detector_processor.post_process_object_detection(
                output,
                threshold=float(np.nextafter(np.float32(0.30), np.float32(-np.inf))),
                target_sizes=torch.tensor([[512, 512]], device="cuda"),
            )[0]
            boxes = detection["boxes"].cpu().tolist()
            scores = detection["scores"].cpu().tolist()
            labels = detection["labels"].cpu().tolist()
            target = self.mapping[row["category_id"]]
            csr, count = detection_csr(
                boxes, scores, labels, target, row["box_xyxy_512"]
            )
            text = self.clip_processor(
                text=[row["prompt"]],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77,
            ).to("cuda")
            visual = self.clip_processor(images=pil, return_tensors="pt").to("cuda")
            a = self.clip.get_text_features(**text)
            b = self.clip.get_image_features(**visual)
            cosine = float(
                (
                    (a / a.norm(dim=-1, keepdim=True))
                    * (b / b.norm(dim=-1, keepdim=True))
                ).sum()
            )
            self.inception(self.transforms(pil).unsqueeze(0).to("cuda"))
            feature = self.feature.flatten().cpu().numpy().astype(np.float32)
        confidence = max(
            (s for s, label in zip(scores, labels) if label == target), default=0.0
        )
        return dict(
            csr=csr,
            clip=cosine,
            target_detection_count=count,
            target_detection_confidence=confidence,
        ), feature


@contextmanager
def generator(
    checked: dict[str, Any], rows: list[dict[str, Any]]
) -> Iterator[PixArtGenerator]:
    import torch

    backend = None
    try:
        backend = PixArtGenerator(checked["models"]["teacher"], rows)
        yield backend
    finally:
        if backend is not None:
            del backend.model, backend.vae, backend.text
        gc.collect()
        torch.cuda.empty_cache()


@contextmanager
def evaluator(checked: dict[str, Any]) -> Iterator[ExternalEvaluator]:
    import torch

    backend = None
    try:
        backend = ExternalEvaluator(checked)
        yield backend
    finally:
        if backend is not None:
            backend.handle.remove()
            del backend.detector, backend.clip, backend.inception
        gc.collect()
        torch.cuda.empty_cache()
