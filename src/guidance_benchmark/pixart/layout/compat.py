"""Tiny CPU compatibility check of pinned APIs; no pretrained model constructors."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from guidance_benchmark.core.io import _atomic_json
from guidance_benchmark.pixart.annotations import digest
from guidance_benchmark.pixart.assets import config, verify_checkout
from guidance_benchmark.pixart.layout.assets import cache_path, paths
from guidance_benchmark.pixart.layout.guidance import (
    Capture,
    energy,
    nudge,
    sample_path,
)
from guidance_benchmark.pixart.layout.protocol import token_indices


def check() -> dict[str, Any]:
    import torch
    from diffusers import Transformer2DModel
    from transformers import T5Tokenizer, T5TokenizerFast, RTDetrImageProcessor
    from types import SimpleNamespace
    from guidance_benchmark.pixart.layout.backends import scheduler, reference_sampler

    verify_checkout(config())
    teacher = str(paths(cache_path())["teacher"])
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
    for category, prompt in [
        ("cat", "A cat sitting."),
        ("stop sign", "A red stop sign."),
        ("potted plant", "A potted plant by a window."),
    ]:
        args = dict(
            max_length=120, padding="max_length", truncation=True, return_tensors="pt"
        )
        a = slow(prompt, **args)
        b = fast(
            prompt, return_offsets_mapping=True, return_special_tokens_mask=True, **args
        )
        assert torch.equal(a.input_ids, b.input_ids) and torch.equal(
            a.attention_mask, b.attention_mask
        )
        assert token_indices(
            prompt,
            category,
            b.offset_mapping[0].tolist(),
            b.special_tokens_mask[0].tolist(),
            True,
            False,
        )
    torch.manual_seed(41)
    model = (
        Transformer2DModel(
            num_attention_heads=2,
            attention_head_dim=4,
            in_channels=4,
            out_channels=8,
            num_layers=2,
            cross_attention_dim=8,
            caption_channels=16,
            norm_type="ada_norm_single",
            num_embeds_ada_norm=1000,
            norm_elementwise_affine=False,
            norm_num_groups=1,
            sample_size=8,
            patch_size=2,
        )
        .eval()
        .requires_grad_(False)
    )
    latent = torch.randn((1, 4, 8, 8), dtype=torch.float16)
    conditional = torch.randn(1, 120, 16)
    unconditional = torch.zeros_like(conditional)
    mask = torch.ones(1, 120, dtype=torch.long)
    # Upstream re-noising unconditionally casts to FP16. Match it on CPU too.
    model.to(torch.float16)
    conditional = conditional.half()
    unconditional = unconditional.half()

    def predict(x: Any, t: int, embedding: Any) -> Any:
        return model(
            x,
            timestep=torch.tensor([t]),
            encoder_hidden_states=embedding,
            encoder_attention_mask=mask,
            added_cond_kwargs={"resolution": None, "aspect_ratio": None},
            return_dict=False,
        )[0].chunk(2, dim=1)[0]

    def cond(x: Any, t: int, observe: bool) -> tuple[Any, None]:
        return predict(x, t, conditional), None

    def objective(x: Any) -> Any:
        with Capture(model, (1,), mask, blocks=2, heads=2, grid=4) as captured:
            predict(x, 809, conditional)
            return energy(captured.mass(), torch.tensor([1.0] * 4 + [0.0] * 12))

    updated, stats = nudge(latent, objective, 0.01)
    assert stats["gradient_rms"] > 0 and torch.isfinite(updated).all()
    upstream = reference_sampler()
    sched = scheduler()
    with torch.no_grad():
        expected = upstream(
            model,
            sched,
            latent,
            latent,
            conditional,
            mask,
            steps=20,
            total_steps=900,
            add_cfg=dict(
                cfg=4.5, uncond_attention_mask=mask, uncond_prompt_embeds=unconditional
            ),
        )
        actual, _ = sample_path(
            latent,
            sched,
            cond,
            lambda x, t: predict(x, t, unconditional),
            lambda *_: torch.tensor(0.0),
            (),
            0,
        )
    assert torch.equal(expected, actual), float((expected - actual).abs().max())
    # Pinned RT-DETR postprocessor uses strict >; move the FP32 threshold down
    # by one representable value, then apply the registered >= test ourselves.
    import numpy as np

    processor = RTDetrImageProcessor()
    output = SimpleNamespace(
        logits=torch.full((1, 1, 80), -100.0),
        pred_boxes=torch.tensor([[[0.5, 0.5, 0.5, 0.5]]]),
    )
    output.logits[0, 0, 0] = torch.logit(torch.tensor(0.30))
    detected = processor.post_process_object_detection(
        output,
        threshold=float(np.nextafter(np.float32(0.30), np.float32(-np.inf))),
        target_sizes=torch.tensor([[512, 512]]),
    )[0]
    assert len(detected["scores"]) == 1
    return dict(
        status="passed",
        tiny_random_model=True,
        real_model_weights_loaded=False,
        tokenizer_id_parity=True,
        attention_gradient_finite=True,
        upstream_zero_guidance_exact=True,
        detector_inclusive_threshold=True,
        upstream_sha256=digest(Path("third_party/GAD/train_gad_distillation.py")),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    _atomic_json(check(), args.output)


if __name__ == "__main__":
    main()
