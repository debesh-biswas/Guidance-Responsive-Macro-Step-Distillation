"""STUDY1 FLUX pair generation (InstanceAssemble), run inside `.venv-ia`.

Standalone on purpose: InstanceAssemble pins diffusers 0.33.1 / transformers
4.51.3, while the project's frozen evaluator pins 0.35.2 / 4.57.1, so this file
imports nothing from the project. It reads a rows JSONL, generates 1024² images,
downsizes them to 512² for the frozen evaluator, and writes `<id>.png` plus
`<id>.meta` (JSON, written last). Scoring is a separate step in `.venv-t2i`.
"""

from __future__ import annotations
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

# name: (model, steps, grounding_ratio, noise stream). Box off = ratio 0: InstanceAssemble's transformer
# always needs layout inputs, and its own way of turning the box off is layout_scale 0 (set at the
# first step when grounding_ratio is 0), which is how the release ends grounding after 30%.
RUNS: dict[str, tuple[str, int, float, str]] = {
    "dev": ("fluxdev", 28, 0.3, "main"),
    "schnell": ("fluxschnell", 4, 0.3, "main"),
    "dev_at_4": ("fluxdev", 4, 0.3, "main"),
    "schnell_box_all": ("fluxschnell", 4, 1.0, "main"),
    "schnell_box_off": ("fluxschnell", 4, 0.0, "main"),
    "reference": ("fluxdev", 28, 0.0, "reference"),
}
MODELS = {"fluxdev": ("black-forest-labs/FLUX.1-dev", "3de623fc3c33e44ffbe2bad470d0f45bccf2eb21"), "fluxschnell": ("black-forest-labs/FLUX.1-schnell", "741f7c3ce8b383c54771c7003378a50191e9efe9")}
SIZE = 1024


def noise_seed(row: dict[str, Any], stream: str) -> int:
    value = f"STUDY1|{stream}|{row['image_id']}|{row['caption_id']}"
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:8], "big") % 2**63


def layout_annos(row: dict[str, Any]) -> list[dict[str, Any]]:
    """One box, scaled from the 512² COCO-derived box to the 1024² canvas, xywh in pixels."""
    x1, y1, x2, y2 = (float(v) * SIZE / 512.0 for v in row["box_xyxy_512"])
    return [dict(text=row["category"], category=row["category"], bbox=[x1, y1, x2 - x1, y2 - y1], hw=[SIZE, SIZE])]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--instanceassemble", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True, help="InstanceAssemble flux/ folder (layout.pth + LoRA)")
    args = parser.parse_args()
    import torch
    from PIL import Image

    sys.path.insert(0, str(args.instanceassemble))
    from src.flux.generate import generate  # noqa: E402  (InstanceAssemble @ 39f98cd)
    from src.layout import Layout  # noqa: E402
    from src.model_utils import load_instanceassemble_flux  # noqa: E402

    rows = [json.loads(line) for line in args.rows.read_text().splitlines()]
    device = torch.device("cuda")
    for model in ("fluxdev", "fluxschnell"):
        names = [n for n, r in RUNS.items() if r[0] == model]
        todo = [(n, row) for n in names for row in rows if not (args.out / n / f"{row['image_id']}.meta").exists()]
        if not todo:
            continue
        repo, rev = MODELS[model]
        from huggingface_hub import snapshot_download

        path = snapshot_download(repo, revision=rev, local_files_only=True)
        pipe, layout_transformer = load_instanceassemble_flux(path, args.weights, torch.bfloat16, device)
        pipe.transformer = None  # generation uses only the layout copy; free the original
        torch.cuda.empty_cache()
        for name, row in todo:
            _, steps, ratio, stream = RUNS[name]
            seed = noise_seed(row, stream)
            layout = Layout(layout_annos(row), max_objs=50)
            torch.cuda.synchronize()
            start = time.perf_counter()
            image = generate(
                pipeline=pipe, layout_transformer=layout_transformer, prompt=row["prompt"],
                generator=torch.Generator(device="cuda").manual_seed(seed), num_inference_steps=steps,
                layout_scale=1.0, grounding_ratio=ratio, layout=layout, height=SIZE, width=SIZE,
            ).images[0]
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            run_dir = args.out / name
            run_dir.mkdir(parents=True, exist_ok=True)
            png = run_dir / f"{row['image_id']}.png"
            image.convert("RGB").resize((512, 512), Image.LANCZOS).save(str(png) + ".tmp", format="PNG")
            os.replace(str(png) + ".tmp", png)
            meta = dict(run=name, model=model, model_revision=rev, seed=seed, steps=steps, grounding_ratio=ratio,
                        box_steps=int(ratio * steps), seconds=seconds, generated_size=SIZE)
            (run_dir / f"{row['image_id']}.meta.tmp").write_text(json.dumps(meta))
            os.replace(run_dir / f"{row['image_id']}.meta.tmp", run_dir / f"{row['image_id']}.meta")
        del pipe, layout_transformer
        torch.cuda.empty_cache()
    print(json.dumps(dict(status="generated", peak_memory_bytes=torch.cuda.max_memory_allocated())))


if __name__ == "__main__":
    main()
