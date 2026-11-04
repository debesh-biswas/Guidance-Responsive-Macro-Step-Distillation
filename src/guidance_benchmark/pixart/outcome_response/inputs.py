"""Read-only E14 pair authentication for the separately registered E16 protocol."""

from __future__ import annotations
import json
import hashlib
from pathlib import Path
from typing import Any
import numpy as np
from guidance_benchmark.core.io import file_sha256


def expected_seed(phase: str, base: int, row: dict[str, Any]) -> int:
    if phase not in ("train", "development"):
        raise ValueError("unregistered data phase")
    prefix = "E14|train" if phase == "train" else "E11|development"
    text = f'{prefix}|{base}|{row["image_id"]}|{row["caption_id"]}'
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big") % 2**63


class PairSource:
    def __init__(self, root: Path, index: int) -> None:
        self.root = root.resolve()
        self.base = (
            self.root / "results/E14-student-response-training" / f"replicate-{index}"
        )
        self.hashes: dict[str, str] = {}
        self.fingerprint = self.json(self.base / "fingerprint.json")
        expected = self.json(
            self.root / "experiments/E13-student-response-pilot/prompt-manifest.json"
        )
        config = self.json(
            self.root / "experiments/E14-student-response-training/config.json"
        )
        accounting = self.json(
            self.root
            / "experiments/E14-student-response-training/final-report/accounting.json"
        )
        report = self.json(
            self.base / "replicate-report.json",
            accounting["jobs"][str(index)]["report_sha256"],
        )
        if (
            self.fingerprint["data"] != expected
            or self.fingerprint["config"] != config
            or self.fingerprint["replicate"] != index
            or report["status"] != "replicate_completed"
        ):
            raise ValueError("frozen E14 identity/config mismatch")
        self.alpha = report["scalar_alpha"]
        self.seeds = report["seeds"]
        self.rows = {}
        for phase, count in (("train", 512), ("development", 64)):
            path = self.base / "data" / f"{phase}.jsonl"
            self.pin(path, expected["output_sha256"][phase])
            rows = [
                json.loads(line)
                for line in path.read_text().splitlines()
                if line.strip()
            ]
            if len(rows) != count or len({r["image_id"] for r in rows}) != count:
                raise ValueError("frozen pair count mismatch")
            self.rows[phase] = rows
            for row in rows:
                prefix = self.base / "pairs" / phase / str(row["image_id"])
                ptr = self.json(Path(str(prefix) + ".commit.json"))
                if ptr["kind"] != "npz" or ptr["fingerprint"] != self.fingerprint:
                    raise ValueError("pair fingerprint mismatch")
                self.pin(Path(str(prefix) + ".npz"), ptr["sha256"])

        for row in self.rows["development"]:
            self.original_scalar(row)
            for method in ("original", "reference"):
                self.reference_score(row, method, "teacher")

    def reference_score(
        self, row: dict[str, Any], method: str, scope: str
    ) -> dict[str, Any]:
        prefix = (
            self.base
            / scope
            / "units"
            / str(self.seeds["development_noise_seed"])
            / str(row["image_id"])
            / method
        )
        gp = Path(str(prefix) + ".generated.commit.json")
        generated = self.json(gp)
        scored = self.json(Path(str(prefix) + ".scored.commit.json"))
        if file_sha256(gp) != scored[".generated.commit.json"]:
            raise ValueError("source generation/score chain mismatch")
        meta = self.json(
            Path(str(prefix) + ".generated.json"), generated[".generated.json"]
        )
        if (
            meta["row"] != row
            or meta["conditioning_row"] != row
            or meta["method"] != method
        ):
            raise ValueError("reference prompt/method mismatch")
        score = self.json(Path(str(prefix) + ".scored.json"), scored[".scored.json"])
        if ".features.npz" in scored:
            self.pin(Path(str(prefix) + ".features.npz"), scored[".features.npz"])
        return score

    def original_scalar(self, row: dict[str, Any]) -> dict[str, Any]:
        return self.reference_score(row, "tdm_scalar", "student")

    def pin(self, path: Path, expected: str | None = None) -> None:
        if not path.resolve().is_relative_to(self.root):
            raise ValueError("source escapes repository")
        actual = file_sha256(path)
        if expected and actual != expected:
            raise ValueError("source hash mismatch: " + str(path))
        old = self.hashes.get(str(path))
        if old is not None and old != actual:
            raise ValueError("source changed during read")
        self.hashes[str(path)] = actual

    def json(self, path: Path, expected: str | None = None) -> Any:
        self.pin(path, expected)
        return json.loads(path.read_text())

    def pair(self, phase: str, row: dict[str, Any]) -> dict[str, Any]:
        if phase not in self.rows or row not in self.rows[phase]:
            raise ValueError("only registered train/development rows allowed")
        path = self.base / "pairs" / phase / f'{row["image_id"]}.npz'
        self.pin(path, self.hashes[str(path)])
        with np.load(path, allow_pickle=False) as z:
            values = {k: z[k].copy() for k in z.files}
        record = json.loads(values.pop("_metadata").tobytes())
        if record["row"] != row or record["phase"] != phase:
            raise ValueError("cached pair identity mismatch")
        base = self.seeds[
            "train_noise_seed" if phase == "train" else "development_noise_seed"
        ]
        if record["seed"] != expected_seed(phase, base, row):
            raise ValueError("cached pair seed mismatch")
        for key in ("state", "delta", "response", "student449", "unguided", "guided"):
            if values[key].shape != (4, 64, 64) or not np.isfinite(values[key]).all():
                raise ValueError("finite64px latent pair required")
        if not np.array_equal(
            values["guided"] - values["unguided"], values["response"]
        ):
            raise ValueError("teacher response identity changed")
        return dict(values, record=record)

    def verify(self) -> None:
        for path, expected in self.hashes.items():
            if file_sha256(Path(path)) != expected:
                raise ValueError("original E14 inputs changed")
