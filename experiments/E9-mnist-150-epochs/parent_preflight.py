"""Archived E9 parent validation; use its immutable reproduction tag."""

import json
from pathlib import Path
import torch
from guidance_benchmark.legacy.mnist.capacity_experiment import (
    verify_legacy_paths,
    source_hashes,
)
from guidance_benchmark.legacy.mnist.capacity_training import normalized, TrainingConfig
from guidance_benchmark.legacy.mnist.capacity_unet import UNetConfig
from guidance_benchmark.legacy.mnist.mnist_data import file_hash
from dataclasses import asdict

import argparse
from guidance_benchmark.core.historical import reject_closed_run


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    reject_closed_run("exp/E9-final")
    base = Path("experiments/E9-mnist-150-epochs")
    verify_legacy_paths(base / "frozen_paths.json")
    m = json.loads(
        Path("experiments/E8-mnist-capacity-teacher/result-manifest.json").read_text()
    )
    assert m["source_sha256"] == source_hashes()
    r = json.loads(Path("reports/e8-mnist-capacity-teacher.json").read_text())
    assert r["git_commit"] == m["executed_commit"] and r["git_dirty"] is False
    assert r["provenance"]["training"] == normalized(asdict(TrainingConfig()))
    assert r["provenance"]["architecture"] == normalized(asdict(UNetConfig()))
    record = {
        "parent_commit": r["git_commit"],
        "frozen_paths": "all matched",
        "families": {},
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
    }
    for family in ("flow", "diffusion"):
        root = Path("results/E8-mnist-capacity-teacher/models")
        names = [
            root / f"{family}-{suffix}"
            for suffix in (
                "recovery.pt",
                "training.json",
                "epoch-20.pt",
                "epoch-50.pt",
                "epoch-100.pt",
            )
        ]
        for path in names:
            assert file_hash(path) == m["artifact_sha256"][str(path)]
        saved = torch.load(
            root / f"{family}-recovery.pt", map_location="cpu", weights_only=True
        )
        metadata = json.loads((root / f"{family}-training.json").read_text())
        assert (
            saved["fingerprint"]
            == metadata["fingerprint"]
            == r["training"][family]["fingerprint"]
        )
        assert saved["next_epoch"] == 101 and len(saved["history"]) == 100
        assert (
            saved["history"] == metadata["history"]
            and saved["snapshots"] == metadata["snapshots"]
        )
        assert saved["global_step"] == 39100
        assert all(
            int(state["step"]) == 39100
            for state in saved["optimizer"]["state"].values()
        )
        count = sum(value.numel() for value in saved["model"].values())
        assert count == 6469889
        record["families"][family] = {
            "next_epoch": saved["next_epoch"],
            "global_step": saved["global_step"],
            "parameter_count": count,
            "cuda_rng_states": len(saved["cuda_rng"]),
            "parent_artifact_hashes": "all matched",
            "optimizer_steps": "all 39100",
        }
        del saved
    (base / "parent-preflight.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
