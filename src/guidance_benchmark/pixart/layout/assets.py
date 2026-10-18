"""Explicit asset preparation and local-only, hash-bound E10 preflight."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import urllib.request
from pathlib import Path
from typing import Any

from guidance_benchmark.core.io import _atomic_json
from guidance_benchmark.pixart.annotations import digest
from guidance_benchmark.pixart.assets import config, verify_checkout
from guidance_benchmark.pixart.layout.protocol import (
    EVALUATORS,
    LABELS,
    SPEC,
    arms,
    load_rows,
    resolved_config,
)

INCEPTION_URL = "https://download.pytorch.org/models/inception_v3_google-0cc3c7bd.pth"
INCEPTION_FILE = "inception_v3_google-0cc3c7bd.pth"
VERSIONS = {
    "torch": "2.8.0",
    "torchvision": "0.23.0",
    "diffusers": "0.35.2",
    "transformers": "4.57.1",
    "accelerate": "0.32.0",
    "numpy": "1.26.4",
}


def cache_path() -> Path:
    value = os.environ.get("HF_HOME", "")
    if not value or not Path(value).is_absolute():
        raise ValueError("HF_HOME must be an absolute user-selected cache path")
    return Path(value)


def pins() -> dict[str, Any]:
    return dict(teacher=config()["models"]["teacher"], **EVALUATORS)


def paths(cache: Path) -> dict[str, Path]:
    return {
        role: cache
        / "hub"
        / ("models--" + p["repo"].replace("/", "--"))
        / "snapshots"
        / p["revision"]
        for role, p in pins().items()
    }


def label_map(detector: Path) -> dict[int, int]:
    labels = json.loads(LABELS.read_text())
    if digest(detector / "config.json") != labels["detector_config_sha256"]:
        raise ValueError("frozen detector config changed")
    names = json.loads((detector / "config.json").read_text())["id2label"]
    rows = labels["rows"]
    if (
        len(rows) != 80
        or len({r["coco_category_id"] for r in rows}) != 80
        or {r["detector_label_id"] for r in rows} != set(range(80))
    ):
        raise ValueError("incomplete or duplicate detector mapping")
    if any(names[str(r["detector_label_id"])] != r["detector_name"] for r in rows):
        raise ValueError("detector label mismatch")
    return {r["coco_category_id"]: r["detector_label_id"] for r in rows}


def source_hashes() -> dict[str, str]:
    files = [
        *Path(__file__).parent.glob("*.py"),
        SPEC,
        Path("experiments/M2-pixart-gad-setup/prompt-manifest.json"),
        LABELS,
        Path("configs/pixart/m2.json"),
        Path("scripts/active/run_e10_scc.sh"),
        Path("scripts/e8_cpu_guard.py"),
        Path("src/guidance_benchmark/core/io.py"),
        Path("src/guidance_benchmark/core/cpu_budget.py"),
        Path("src/guidance_benchmark/pixart/assets.py"),
        Path("src/guidance_benchmark/pixart/annotations.py"),
        Path("experiments/E10-pixart-layout-headroom/budget.json"),
    ]
    return {str(p): digest(p) for p in sorted(files)}


def preflight(cache: Path, data: Path) -> dict[str, Any]:
    """No model constructors, network, or confirmation-file reads."""
    verify_checkout(config())
    versions = {name: importlib.metadata.version(name) for name in VERSIONS}
    if any(versions[k].split("+")[0] != v for k, v in VERSIONS.items()):
        raise ValueError("E10 requires the existing pinned .venv-t2i environment")
    models = paths(cache)
    load_rows(data, "selection")
    required = {
        "teacher": [
            "tokenizer/spiece.model",
            "text_encoder/model.safetensors.index.json",
            "transformer/diffusion_pytorch_model.safetensors",
            "vae/diffusion_pytorch_model.safetensors",
        ],
        "detector": ["config.json", "preprocessor_config.json"],
        "clip": ["config.json", "preprocessor_config.json", "vocab.json", "merges.txt"],
    }
    for role, names in required.items():
        for name in names:
            if not (models[role] / name).is_file():
                raise ValueError(f"missing {role}/{name}; prepare E10 assets first")
    index = json.loads(
        (models["teacher"] / "text_encoder/model.safetensors.index.json").read_text()
    )
    for shard in set(index["weight_map"].values()):
        if not (models["teacher"] / "text_encoder" / shard).is_file():
            raise ValueError("missing T5 shard")
    for role in ("detector", "clip"):
        if not any(
            (models[role] / name).is_file()
            for name in ("model.safetensors", "pytorch_model.bin")
        ):
            raise ValueError("missing evaluator weights: " + role)
    label_map(models["detector"])
    inception = cache / "e10" / INCEPTION_FILE
    if not inception.is_file() or not digest(inception).startswith("0cc3c7bd"):
        raise ValueError("missing or invalid pinned Inception weights")
    model_hashes = {
        role: {
            str(p.relative_to(folder)): digest(p)
            for p in sorted(folder.rglob("*"))
            if p.is_file()
            and p.suffix in (".json", ".model", ".txt", ".safetensors", ".bin")
        }
        for role, folder in models.items()
    }
    return dict(
        protocol="E10",
        resolved_config=resolved_config(),
        models={k: str(v.resolve()) for k, v in models.items()},
        pins=pins(),
        model_sha256=model_hashes,
        inception=str(inception),
        inception_sha256=digest(inception),
        versions=versions,
        software={
            d.metadata["Name"]: d.version
            for d in importlib.metadata.distributions()
            if d.metadata.get("Name")
        },
        source=source_hashes(),
        manifest_sha256=digest(data / "manifest.json"),
        selection_sha256=digest(data / "selection.jsonl"),
        grid=[a.record() for a in arms()],
    )


def fetch(cache: Path) -> None:
    """Download pinned public files only; never instantiate models or install packages."""
    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    for model in pins().values():
        siblings = api.list_repo_files(model["repo"], revision=model["revision"])
        patterns = ["*.json", "*.txt", "*.model", "*.safetensors"]
        if not any(name.endswith(".safetensors") for name in siblings):
            patterns.append("pytorch_model.bin")
        snapshot_download(
            model["repo"],
            revision=model["revision"],
            cache_dir=cache / "hub",
            allow_patterns=patterns,
            ignore_patterns=["*fp16*", "*onnx*"],
            max_workers=2,
        )
    target = cache / "e10" / INCEPTION_FILE
    if target.is_file():
        if not digest(target).startswith("0cc3c7bd"):
            raise ValueError("existing Inception hash mismatch")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".pth.part")
    with (
        urllib.request.urlopen(INCEPTION_URL, timeout=120) as response,
        temporary.open("wb") as output,
    ):
        if response.headers.get_content_type() not in (
            "application/octet-stream",
            "binary/octet-stream",
            "application/x-www-form-urlencoded",
        ):
            raise ValueError("unexpected weight download content type")
        count = 0
        while chunk := response.read(1024 * 1024):
            count += len(chunk)
            if count > 150 * 1024 * 1024:
                raise ValueError("Inception download exceeds size limit")
            output.write(chunk)
    if not digest(temporary).startswith("0cc3c7bd"):
        raise ValueError("downloaded Inception hash mismatch")
    temporary.replace(target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fetch", "check"))
    parser.add_argument("--data", type=Path, default=Path("data/coco2017-prompts"))
    parser.add_argument("--output", type=Path, default=Path("results/E10-assets.json"))
    args = parser.parse_args()
    cache = cache_path()
    if args.action == "fetch":
        fetch(cache)
    _atomic_json(preflight(cache, args.data), args.output)


if __name__ == "__main__":
    main()
