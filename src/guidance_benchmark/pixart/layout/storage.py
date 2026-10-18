"""Atomic generated/scored units with immutable fingerprints and integrity pointers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from guidance_benchmark.core.io import _atomic_json, _atomic_npz
from guidance_benchmark.pixart.annotations import digest


class Store:
    def __init__(self, root: Path, fingerprint: dict[str, Any]) -> None:
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        path = root / "fingerprint.json"
        if path.exists():
            if json.loads(path.read_text()) != fingerprint:
                raise ValueError(
                    "E10 source/config/input fingerprint mismatch; use a fresh root"
                )
        else:
            _atomic_json(fingerprint, path)
        self.fingerprint = fingerprint

    def path(self, key: str, suffix: str) -> Path:
        if any(part in ("", "..", ".") for part in key.split("/")) or key.startswith(
            "/"
        ):
            raise ValueError("unsafe unit key")
        return self.root / "units" / Path(key + suffix)

    def load(self, key: str, stage: str) -> dict[str, Any] | None:
        pointer = self.path(key, f".{stage}.commit.json")
        if not pointer.exists():
            return None
        if stage not in ("generated", "scored"):
            raise ValueError("unknown stage")
        if stage == "scored" and self.load(key, "generated") is None:
            raise ValueError("score without generation")
        meta = json.loads(pointer.read_text())
        for suffix, expected in meta.items():
            if (
                not self.path(key, suffix).is_file()
                or digest(self.path(key, suffix)) != expected
            ):
                raise ValueError("unit integrity mismatch: " + key + suffix)
        return json.loads(self.path(key, f".{stage}.json").read_text())

    def generated(
        self, key: str, image: np.ndarray | None, metadata: dict[str, Any]
    ) -> None:
        files = {}
        metadata = dict(metadata)
        latent = metadata.pop("_latent", None)
        if latent is not None:
            if not np.isfinite(latent).all():
                raise ValueError("nonfinite saved endpoint")
            path = self.path(key, ".latent.npz")
            _atomic_npz(path, latent=latent)
            files[".latent.npz"] = digest(path)
        if image is not None:
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
                raise ValueError("uint8 RGB image required")
            path = self.path(key, ".png")
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".png.tmp")
            Image.fromarray(image).save(temporary, format="PNG")
            temporary.replace(path)
            files[".png"] = digest(path)
        meta = self.path(key, ".generated.json")
        _atomic_json(metadata, meta)
        files[".generated.json"] = digest(meta)
        _atomic_json(files, self.path(key, ".generated.commit.json"))

    def scored(
        self, key: str, score: dict[str, Any], feature: np.ndarray | None
    ) -> None:
        if self.load(key, "generated") is None:
            raise ValueError("score without committed generation")
        files = {
            ".generated.commit.json": digest(self.path(key, ".generated.commit.json"))
        }
        if feature is not None:
            feature = np.asarray(feature, dtype=np.float32)
            if feature.ndim != 1 or not np.isfinite(feature).all():
                raise ValueError("finite feature vector required")
            path = self.path(key, ".features.npz")
            _atomic_npz(path, feature=feature)
            files[".features.npz"] = digest(path)
        meta = self.path(key, ".scored.json")
        _atomic_json(score, meta)
        files[".scored.json"] = digest(meta)
        _atomic_json(files, self.path(key, ".scored.commit.json"))

    def feature(self, key: str) -> np.ndarray:
        if self.load(key, "scored") is None:
            raise ValueError("missing committed score")
        with np.load(self.path(key, ".features.npz"), allow_pickle=False) as value:
            return value["feature"].copy()

    def frozen(self, name: str) -> dict[str, Any] | None:
        path = self.root / (name + ".json")
        pointer = self.root / (name + ".sha256.json")
        if not pointer.exists():
            return None
        if json.loads(pointer.read_text())["sha256"] != digest(path):
            raise ValueError("immutable record integrity mismatch: " + name)
        return json.loads(path.read_text())

    def freeze(self, name: str, value: dict[str, Any]) -> None:
        old = self.frozen(name)
        if old is not None:
            if old != value:
                raise ValueError("immutable record changed: " + name)
            return
        path = self.root / (name + ".json")
        _atomic_json(value, path)
        _atomic_json(dict(sha256=digest(path)), self.root / (name + ".sha256.json"))
