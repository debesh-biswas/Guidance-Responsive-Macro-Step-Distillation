"""One synthetic CPU-only compatibility sample for the frozen E10 evaluators."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any


def check(manifest: Path) -> dict[str, Any]:
    import numpy as np
    import torch
    from PIL import Image
    from transformers import (
        AutoImageProcessor,
        CLIPModel,
        CLIPProcessor,
        RTDetrForObjectDetection,
    )
    from torchvision.models import Inception_V3_Weights, inception_v3
    from guidance_benchmark.pixart.layout.assets import label_map

    started = time.perf_counter()
    checked = json.loads(manifest.read_text())
    models = checked["models"]
    torch.manual_seed(0)
    image = Image.new("RGB", (512, 512), (127, 127, 127))
    mapping = label_map(Path(models["detector"]))
    processor = AutoImageProcessor.from_pretrained(
        models["detector"], local_files_only=True, use_fast=False
    )
    detector = (
        RTDetrForObjectDetection.from_pretrained(
            models["detector"], local_files_only=True
        )
        .float()
        .eval()
        .requires_grad_(False)
    )
    with torch.no_grad():
        output = detector(**processor(images=image, return_tensors="pt"))
        detections = processor.post_process_object_detection(
            output,
            threshold=float(np.nextafter(np.float32(0.30), np.float32(-np.inf))),
            target_sizes=torch.tensor([[512, 512]]),
        )[0]
    assert len(mapping) == 80
    assert torch.isfinite(detections["boxes"]).all()
    assert torch.isfinite(detections["scores"]).all()
    assert ((detections["labels"] >= 0) & (detections["labels"] < 80)).all()
    del detector, output

    clip_processor = CLIPProcessor.from_pretrained(
        models["clip"], local_files_only=True
    )
    clip = (
        CLIPModel.from_pretrained(models["clip"], local_files_only=True)
        .float()
        .eval()
        .requires_grad_(False)
    )
    with torch.no_grad():
        text = clip.get_text_features(
            **clip_processor(
                text=["A synthetic gray image."],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77,
            )
        )
        visual = clip.get_image_features(
            **clip_processor(images=image, return_tensors="pt")
        )
    assert text.shape == visual.shape == (1, 512)
    assert torch.isfinite(text).all() and torch.isfinite(visual).all()
    assert text.norm() > 0 and visual.norm() > 0
    del clip

    inception = inception_v3(
        weights=None, aux_logits=True, transform_input=True, init_weights=False
    )
    inception.load_state_dict(
        torch.load(checked["inception"], map_location="cpu", weights_only=True)
    )
    inception.float().eval().requires_grad_(False)
    features = []
    handle = inception.avgpool.register_forward_hook(
        lambda module, inputs, value: features.append(value.detach())
    )
    try:
        with torch.no_grad():
            inception(
                Inception_V3_Weights.IMAGENET1K_V1.transforms()(image).unsqueeze(0)
            )
    finally:
        handle.remove()
    assert features[0].flatten(1).shape == (1, 2048)
    assert torch.isfinite(features[0]).all()
    return dict(
        status="passed",
        input="one synthetic 512x512 constant RGB image",
        samples=1,
        device="cpu",
        dtype="float32",
        detector="local pinned weights, processor and all80 labels compatible",
        clip_feature_shape=[1, 512],
        inception_feature_shape=[1, 2048],
        all_outputs_finite=True,
        scientific_scores_reported=False,
        teacher_called=False,
        real_dataset_read=False,
        seconds=time.perf_counter() - started,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = check(args.manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
