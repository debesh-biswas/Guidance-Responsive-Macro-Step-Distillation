"""Atomic hash-committed pair arrays and trusted local recovery states."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from guidance_benchmark.core.io import _atomic_json, _atomic_npz, _atomic_torch_save
from guidance_benchmark.pixart.annotations import digest


class Artifacts:
    def __init__(self, root: Path, fingerprint: dict[str, Any]) -> None:
        self.root, self.fingerprint = root, fingerprint
        root.mkdir(parents=True, exist_ok=True)
        path = root / "fingerprint.json"
        if path.exists() and json.loads(path.read_text()) != fingerprint:
            raise ValueError("response source/config/input mismatch")
        if not path.exists():
            _atomic_json(fingerprint, path)

    def path(self, key: str, suffix: str) -> Path:
        if (
            not key
            or key.startswith("/")
            or any(p in ("", ".", "..") for p in key.split("/"))
        ):
            raise ValueError("unsafe response key")
        return self.root / (key + suffix)

    def read(self, key: str, kind: str) -> Any:
        if kind not in ("npz", "pt"):
            raise ValueError("unsupported artifact kind")
        path, pointer = self.path(key, "." + kind), self.path(key, ".commit.json")
        if not pointer.exists():
            return None
        record = json.loads(pointer.read_text())
        if (
            record["kind"] != kind
            or record["fingerprint"] != self.fingerprint
            or digest(path) != record["sha256"]
        ):
            raise ValueError("response artifact integrity mismatch")
        if kind == "pt":
            # Only our own checksummed atomic checkpoint, never external input.
            return torch.load(path, map_location="cpu", weights_only=False)
        with np.load(path, allow_pickle=False) as arrays:
            return {k: arrays[k].copy() for k in arrays.files}

    def write(self, key: str, kind: str, value: Any) -> None:
        path = self.path(key, "." + kind)
        if kind == "npz":
            if any(not np.isfinite(v).all() for v in value.values()):
                raise ValueError("nonfinite pair array")
            _atomic_npz(path, **value)
        elif kind == "pt":
            _atomic_torch_save(value, path)
        else:
            raise ValueError("unsupported artifact kind")
        _atomic_json(
            dict(kind=kind, sha256=digest(path), fingerprint=self.fingerprint),
            self.path(key, ".commit.json"),
        )
