"""Eight fixed selection prompts through the upstream nested sampler; SCC only."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

from guidance_benchmark.pixart.annotations import digest
from guidance_benchmark.pixart.assets import config
from guidance_benchmark.pixart.smoke import atomic, namespace, now


def save_grids(root: Path, frames: dict[str, list[Any]]) -> None:
    from PIL import Image, ImageDraw

    if any(len(images) != 8 for images in frames.values()):
        raise ValueError("eight fixed images per grid required")
    canvas = Image.new("RGB", (8 * 256, len(frames) * 288), "white")
    draw = ImageDraw.Draw(canvas)
    for r, (role, images) in enumerate(frames.items()):
        separate = Image.new("RGB", (4 * 256, 2 * 288), "white")
        label = ImageDraw.Draw(separate)
        folder = root / role
        folder.mkdir(parents=True, exist_ok=True)
        for c, image in enumerate(images):
            tile = image.resize((256, 256))
            canvas.paste(tile, (c * 256, r * 288 + 24))
            draw.text((c * 256 + 3, r * 288 + 3), f"{role} | index {c}", fill="black")
            x, y = (c % 4) * 256, (c // 4) * 288
            separate.paste(tile, (x, y + 24))
            label.text((x + 3, y + 3), f"{role} | index {c}", fill="black")
        separate.save(folder / "grid.png", dpi=(300, 300))
    canvas.save(root / "comparison.png", dpi=(300, 300))


def sample(root: Path, data: Path, cfg: dict[str, Any], variant: int) -> None:
    if not os.environ.get("JOB_ID"):
        raise ValueError("real sampling requires a user-submitted SCC job")
    import torch
    from PIL import Image
    from diffusers import AutoencoderKL, DDPMScheduler, Transformer2DModel
    from transformers import T5EncoderModel, T5Tokenizer
    from guidance_benchmark.pixart.runtime import Checkpoint

    torch.manual_seed(cfg["generation_seed"])
    torch.cuda.manual_seed_all(cfg["generation_seed"])
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    checked = json.loads((root / "preflight.json").read_text())
    models = checked["models"]
    if digest(data / "selection.jsonl") != checked["inputs"]["selection.jsonl"]:
        raise ValueError("selection prompts changed")
    prompts = [
        json.loads(line) for line in (data / "selection.jsonl").read_text().splitlines()
    ][:8]
    if len(prompts) != 8:
        raise ValueError("eight selection rows required")
    values = namespace()
    tokenizer = T5Tokenizer.from_pretrained(
        models["teacher"], subfolder="tokenizer", local_files_only=True
    )
    encoder = (
        T5EncoderModel.from_pretrained(
            models["teacher"],
            subfolder="text_encoder",
            torch_dtype=torch.float16,
            local_files_only=True,
        )
        .to("cuda")
        .eval()
    )
    vae = (
        AutoencoderKL.from_pretrained(
            models["teacher"],
            subfolder="vae",
            torch_dtype=torch.float16,
            local_files_only=True,
        )
        .to("cuda")
        .eval()
    )
    scheduler = DDPMScheduler(
        beta_start=0.0001,
        beta_end=0.02,
        beta_schedule="linear",
        steps_offset=1,
        clip_sample=False,
        rescale_betas_zero_snr=False,
    )
    scheduler.config.prediction_type = "epsilon"
    frames = {}
    with torch.no_grad():
        for role in ("teacher", "gad", "tdm"):
            folder = root / "samples" / role
            folder.mkdir(parents=True, exist_ok=True)
            if role == "tdm":
                armroot = root / f"attempt-{variant}" / "tdm"
                fp = json.loads((armroot / "resolved.json").read_text())
                saved = Checkpoint(armroot, fp).latest()
                if saved is None or saved["step"] != 20:
                    raise ValueError("completed TDM checkpoint required")
                model = Transformer2DModel.from_pretrained(
                    models["teacher"], subfolder="transformer", local_files_only=True
                )
                model.load_state_dict(saved["models"]["unet"])
                del saved
            elif role == "gad":
                model = Transformer2DModel.from_pretrained(
                    models["gad"], local_files_only=True
                )
            else:
                model = Transformer2DModel.from_pretrained(
                    models["teacher"], subfolder="transformer", local_files_only=True
                )
            model.to(device="cuda", dtype=torch.float16).eval()
            frames[role] = []
            for index, row in enumerate(prompts):
                seed = cfg["generation_seed"] + index
                meta = dict(
                    prompt=row,
                    seed=seed,
                    role=role,
                    model_revisions=cfg["models"],
                    steps=cfg["teacher_steps"]
                    if role == "teacher"
                    else cfg["student_steps"],
                    cfg=cfg["cfg"] if role == "teacher" else 0.0,
                    total_steps=cfg["total_steps"],
                    sources=json.loads((root / "run-source.json").read_text())
                    if (root / "run-source.json").exists()
                    else checked["model_sha256"],
                    checkpoint=digest(
                        root / f"attempt-{variant}" / "tdm" / "latest.json"
                    )
                    if role == "tdm"
                    else None,
                )
                path = folder / f"{index:03d}.png"
                pointer = path.with_suffix(".json")
                if pointer.exists():
                    old = json.loads(pointer.read_text())
                    if old["config"] != meta or digest(path) != old["sha256"]:
                        raise ValueError(
                            "saved sample configuration/integrity mismatch"
                        )
                else:
                    torch.cuda.synchronize()
                    sample_start = time.perf_counter()
                    token = tokenizer(
                        [row["prompt"]],
                        padding="max_length",
                        max_length=120,
                        truncation=True,
                        return_tensors="pt",
                    ).to("cuda")
                    embed = encoder(
                        token.input_ids,
                        attention_mask=token.attention_mask,
                        return_dict=False,
                    )[0]
                    noise = torch.randn(
                        (1, 4, 64, 64),
                        generator=torch.Generator(device="cuda").manual_seed(seed),
                        device="cuda",
                        dtype=torch.float16,
                    )
                    extra = None
                    if role == "teacher":
                        empty = tokenizer(
                            [""],
                            padding="max_length",
                            max_length=120,
                            return_tensors="pt",
                        ).to("cuda")
                        extra = dict(
                            cfg=cfg["cfg"],
                            uncond_attention_mask=empty.attention_mask,
                            uncond_prompt_embeds=encoder(
                                empty.input_ids,
                                attention_mask=empty.attention_mask,
                                return_dict=False,
                            )[0],
                        )
                    torch.cuda.synchronize()
                    denoise_start = time.perf_counter()
                    latent = values["generate_new"](
                        model,
                        scheduler,
                        noise,
                        noise,
                        embed,
                        token.attention_mask,
                        steps=meta["steps"],
                        total_steps=cfg["total_steps"],
                        add_cfg=extra,
                    )
                    torch.cuda.synchronize()
                    denoise_seconds = time.perf_counter() - denoise_start
                    image = vae.decode(
                        latent / vae.config.scaling_factor, return_dict=False
                    )[0]
                    pixels = (
                        ((image[0].float().clamp(-1, 1) + 1) * 127.5)
                        .round()
                        .byte()
                        .permute(1, 2, 0)
                        .cpu()
                        .numpy()
                    )
                    temporary = path.with_suffix(".tmp")
                    Image.fromarray(pixels).save(temporary, format="PNG")
                    temporary.replace(path)
                    atomic(
                        dict(
                            config=meta,
                            sha256=digest(path),
                            created_at=now(),
                            denoise_seconds=denoise_seconds,
                            end_to_end_seconds=time.perf_counter() - sample_start,
                        ),
                        pointer,
                    )
                with Image.open(path) as image:
                    frames[role].append(image.copy())
            del model
            torch.cuda.empty_cache()
    save_grids(root / "samples", frames)
    atomic(
        dict(
            status="completed",
            created_at=now(),
            prompts=prompts,
            sampler="upstream generate_new, total_steps900; teacher20 CFG4.5, students4 no CFG",
            quality_claim=False,
            latency={
                role: [
                    json.loads((root / "samples" / role / f"{i:03d}.json").read_text())[
                        "denoise_seconds"
                    ]
                    for i in range(8)
                ]
                for role in frames
            },
            files={
                str(p.relative_to(root)): digest(p)
                for p in (root / "samples").rglob("*.png")
            },
        ),
        root / "sampling.json",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/pixart/m2.json"))
    parser.add_argument("--variant", type=int, required=True)
    args = parser.parse_args()
    sample(args.root, args.data, config(args.config), args.variant)


if __name__ == "__main__":
    main()
