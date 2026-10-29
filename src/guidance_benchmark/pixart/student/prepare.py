"""Hash-bound train-only caption order and bounded GPU text conditioning."""

from __future__ import annotations
import gc
import fcntl
import json
import shutil
import time
from pathlib import Path
from typing import Any
import torch
from guidance_benchmark.core.io import _atomic_json
from guidance_benchmark.pixart.annotations import digest
from guidance_benchmark.pixart.assets import model_paths
from guidance_benchmark.pixart.layout.assets import preflight, cache_path
from guidance_benchmark.pixart.runtime import CachedEncoder
from guidance_benchmark.pixart.student.conditioning import ConditioningStore
from guidance_benchmark.pixart.student.protocol import config, sources, ordered_rows
from guidance_benchmark.pixart.student.runtime import GracefulStop, stopping

EXTRA_PROMPTS = [
    "",
    "A photo of a cat",
    "A photo of a dog",
    "A photo of a panda",
    "A photo of a pikachu",
]


def data(root: Path) -> dict[str, Any]:
    cfg = config()
    for name, expected in cfg["input_sha256"].items():
        if digest(Path(name)) != expected:
            raise ValueError("E12 input file changed: " + name)
    path = root / "train-prompts.jsonl"
    manifest = root / "train-manifest.json"
    if manifest.exists():
        value = json.loads(manifest.read_text())
        if value["config_sha256"] != digest(
            Path("experiments/E12-pixart-student-baselines/config.json")
        ) or value["sha256"] != digest(path):
            raise ValueError("training order/config mismatch")
        return value
    rows = [
        json.loads(line)
        for line in Path("data/coco2017-prompts/train_prompt.jsonl")
        .read_text()
        .splitlines()
    ]
    dev = [
        json.loads(line)
        for line in Path("data/e11-pixart-prompts/development.jsonl")
        .read_text()
        .splitlines()
    ]
    chosen = ordered_rows(rows, cfg["training_rows"], cfg["order_seed"])
    if {r["image_id"] for r in chosen} & {r["image_id"] for r in dev}:
        raise ValueError("train/development image overlap")
    root.mkdir(parents=True, exist_ok=True)
    content = "".join(json.dumps(row, sort_keys=True) + "\n" for row in chosen)
    if path.exists():
        if path.read_text() != content:
            raise ValueError(
                "orphaned training order differs from registered deterministic order"
            )
    else:
        tmp = path.with_suffix(".jsonl.tmp")
        tmp.write_text(content)
        tmp.replace(path)
    value = dict(
        sha256=digest(path),
        count=len(chosen),
        config_sha256=digest(
            Path("experiments/E12-pixart-student-baselines/config.json")
        ),
        source_sha256=cfg["input_sha256"],
        order_seed=cfg["order_seed"],
    )
    _atomic_json(value, manifest)
    return value


def common(root: Path) -> dict[str, Any]:
    root.mkdir(parents=True, exist_ok=True)
    with (root / "metadata.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        return _common(root)


def _common(root: Path) -> dict[str, Any]:
    if (root / "report.json").exists() and not (root / "prepared.json").exists():
        raise ValueError("foreign output root")
    cfg = config()
    manifest = data(root)
    checked = preflight(cache_path(), Path("data/coco2017-prompts"))
    tiny = model_paths(cfg["pins"], cache_path())["vae"]
    tiny_hash = {
        str(p.relative_to(tiny)): digest(p)
        for p in tiny.rglob("*")
        if p.is_file() and p.suffix in (".json", ".safetensors")
    }
    from guidance_benchmark.pixart.response.protocol import calibration

    fp = dict(
        calibration=calibration(),
        unit="E12",
        config=cfg,
        sources=sources(),
        order_sha256=manifest["sha256"],
        model_sha256=checked["model_sha256"],
        vae_sha256=tiny_hash,
        versions=checked["versions"],
        software=checked["software"],
    )
    cache_fp = dict(
        unit="E12-conditioning",
        order_sha256=manifest["sha256"],
        teacher=checked["model_sha256"]["teacher"],
        shape=cfg["cache_shape"],
        dtype=cfg["cache_dtype"],
    )
    value = dict(
        fingerprint=fp,
        cache_fingerprint=cache_fp,
        models=dict(checked["models"], vae=str(tiny)),
        evaluator=checked,
    )
    path = root / "prepared.json"
    if path.exists() and json.loads(path.read_text()) != value:
        raise ValueError("E12 sources/models/data/software changed; refuse resume")
    _atomic_json(value, path)
    return value


def embeddings(root: Path, prepared: dict[str, Any], started: float) -> dict[str, Any]:
    from transformers import T5Tokenizer, T5EncoderModel

    cfg = config()
    path = root / "conditioning.sqlite"
    if (
        not path.exists()
        and shutil.disk_usage(root).free < cfg["free_space_gib"] * 1024**3
    ):
        raise ValueError("insufficient registered embedding/checkpoint disk reserve")
    with ConditioningStore(path, prepared["cache_fingerprint"]) as store:
        complete = store.db.execute(
            "SELECT value FROM metadata WHERE key='complete'"
        ).fetchone()
        if complete:
            return dict(
                status="completed",
                **store.require_complete(),
                bytes=path.stat().st_size,
            )
        teacher = prepared["models"]["teacher"]
        tokenizer = T5Tokenizer.from_pretrained(
            teacher, subfolder="tokenizer", local_files_only=True, legacy=True
        )
        encoder = (
            T5EncoderModel.from_pretrained(
                teacher,
                subfolder="text_encoder",
                torch_dtype=torch.float16,
                local_files_only=True,
            )
            .eval()
            .requires_grad_(False)
            .cuda()
        )
        prompts = [
            json.loads(line)["prompt"]
            for line in (root / "train-prompts.jsonl").read_text().splitlines()
        ] + EXTRA_PROMPTS
        batch = cfg["precompute_batch"]
        with torch.no_grad():
            for offset in range(0, len(prompts), batch):
                token = tokenizer(
                    prompts[offset : offset + batch],
                    padding="max_length",
                    max_length=120,
                    truncation=True,
                    return_tensors="pt",
                )
                keys = [
                    CachedEncoder.key(ids, mask)
                    for ids, mask in zip(token.input_ids, token.attention_mask)
                ]
                needed = []
                for i, key in enumerate(keys):
                    if store.contains(key):
                        store.get(key)
                    else:
                        needed.append(i)
                if needed:
                    value = (
                        encoder(
                            token.input_ids[needed].cuda(),
                            attention_mask=token.attention_mask[needed].cuda(),
                            return_dict=False,
                        )[0]
                        .cpu()
                        .numpy()
                    )
                    for index, embedding in zip(needed, value):
                        store.put(keys[index], embedding)
                if stopping() or time.monotonic() - started >= cfg["soft_stop_seconds"]:
                    raise GracefulStop("conditioning rows atomically saved")
                if offset % 256 == 0:
                    _atomic_json(
                        dict(
                            committed_prompt_cursor=min(offset + batch, len(prompts)),
                            total=len(prompts),
                        ),
                        root / "conditioning-progress.json",
                    )
        count, _ = store.root_hash()
        store.mark_complete(count)
        value = store.require_complete()
        del encoder
        gc.collect()
        torch.cuda.empty_cache()
        return dict(status="completed", **value, bytes=path.stat().st_size)
