"""Pin/fetch public model files, or verify local-only prerequisites; no model calls."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import subprocess
from pathlib import Path
from typing import Any

from guidance_benchmark.pixart.annotations import digest


def config(path: Path = Path("configs/pixart/m2.json")) -> dict[str, Any]:
    data = json.loads(path.read_text())
    if (
        data["iterations"] != 20
        or data["batch"] != 64
        or data["checkpoint_interval"] != 5
    ):
        raise ValueError("unexpected M2 timing protocol")
    if (
        abs(data["fake_lr"] / 5 - data["student_lr"]) > 1e-12
        or data["h"] <= 0
        or data["total_steps"] != 900
    ):
        raise ValueError("invalid M2 learning-rate ratio, perturbation or schedule")
    return data


def model_paths(cfg: dict[str, Any], cache: Path) -> dict[str, Path]:
    return {
        role: cache
        / "hub"
        / ("models--" + v["repo"].replace("/", "--"))
        / "snapshots"
        / v["revision"]
        for role, v in cfg["models"].items()
    }


def verify_checkout(cfg: dict[str, Any]) -> None:
    repo = Path("third_party/GAD")
    actual = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    dirty = subprocess.check_output(
        ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
        text=True,
    )
    if (
        actual != cfg["upstream"]["commit"]
        or dirty
        or digest(repo / "train_gad_distillation.py")
        != cfg["upstream"]["script_sha256"]
    ):
        raise ValueError("GAD checkout/source differs from pinned revision")


def preflight(
    cfg: dict[str, Any], data: Path, cache: Path, versions: bool = True
) -> dict[str, Any]:
    verify_checkout(cfg)
    manifest = json.loads((data / "manifest.json").read_text())
    # Confirmation contents are never opened by preflight or smoke.
    for name in ("train_prompt.jsonl", "selection.jsonl"):
        if digest(data / name) != manifest["output_sha256"][name]:
            raise ValueError("prompt/selection integrity mismatch")
    models = model_paths(cfg, cache)
    required = {
        "teacher": [
            "model_index.json",
            "tokenizer/spiece.model",
            "text_encoder/model.safetensors.index.json",
            "transformer/diffusion_pytorch_model.safetensors",
            "vae/diffusion_pytorch_model.safetensors",
        ],
        "gad": ["config.json", "diffusion_pytorch_model.safetensors"],
        "vae": ["config.json", "diffusion_pytorch_model.safetensors"],
    }
    for role, names in required.items():
        for name in names:
            if not (models[role] / name).is_file():
                raise ValueError(
                    f"missing pinned local model file: {role}/{name}; run assets fetch first"
                )
    shard_index = json.loads(
        (models["teacher"] / "text_encoder/model.safetensors.index.json").read_text()
    )
    for shard in set(shard_index["weight_map"].values()):
        if not (models["teacher"] / "text_encoder" / shard).is_file():
            raise ValueError("missing T5 shard")
    if versions:
        expected = {
            "torch": "2.8.0",
            "torchvision": "0.23.0",
            "diffusers": "0.35.2",
            "transformers": "4.57.1",
            "accelerate": "0.32.0",
            "numpy": "1.26.4",
        }
        for package, version in expected.items():
            if importlib.metadata.version(package).split("+")[0] != version:
                raise ValueError(f"wrong {package} version; build .venv-t2i")
    return dict(
        models={role: str(path.resolve()) for role, path in models.items()},
        manifest_sha256=digest(data / "manifest.json"),
        inputs=manifest["output_sha256"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fetch", "check"))
    parser.add_argument("--config", type=Path, default=Path("configs/pixart/m2.json"))
    parser.add_argument("--data", type=Path, default=Path("data/coco2017-prompts"))
    args = parser.parse_args()
    cache = Path(os.environ.get("HF_HOME", ""))
    if not os.environ.get("HF_HOME") or not cache.is_absolute():
        raise ValueError("HF_HOME must be your absolute SCC cache path")
    cfg = config(args.config)
    if args.action == "fetch":
        from huggingface_hub import snapshot_download

        for model in cfg["models"].values():
            snapshot_download(
                model["repo"],
                revision=model["revision"],
                cache_dir=cache / "hub",
                allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt"],
                ignore_patterns=["*fp16*", "taesdxl_*"],
                max_workers=2,
            )
    else:
        preflight(cfg, args.data, cache)


if __name__ == "__main__":
    main()
