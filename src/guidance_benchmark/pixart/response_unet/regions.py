"""A25 stage 1: recompute the edit regions the run-A and run-B students used (noise verified against the stored hash)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

E38 = Path("results/E38-clean-background-large-confirmation")
E46 = Path("results/E46-run-a-evaluation")
RUN_B, RUN_A = "combo_full_n2_e030_p075_rmask", "runa_push_p075"


def stored(root: Path, rep: int, shard: int, image_id: int, method: str) -> dict[str, Any]:
    hits = list((root / f"confirm-replicate-{rep}/shard-{shard}/student/units").glob(f"*/{image_id}/{method}.generated.json"))
    if len(hits) != 1:
        raise FileNotFoundError(f"{method} {image_id}: expected one stored generation, found {len(hits)}")
    return json.loads(hits[0].read_text())


def noise_for(be: Any, g: dict[str, Any]) -> torch.Tensor:
    z = be.noise(int(g["noise_seed"]))
    if hashlib.sha256(z.cpu().numpy().tobytes()).hexdigest() != g["initial_noise_sha256"]:
        raise ValueError("regenerated noise differs from the stored generation")
    return z


def run(root: Path, be: Any, rows: list[dict[str, Any]], rep: int, shard: int) -> dict[str, Any]:
    count = dict(student_forwards=0, student_backwards=0, teacher_forwards=0)
    MB, MA, ids = [], [], []
    for row in rows:
        zb = noise_for(be, stored(E38, rep, shard, row["image_id"], RUN_B))
        zb = be.nudge_n(row, zb, 899, 2, 0.03, count)  # run B: 2 half nudges at 899, then step 1
        MB.append(be.inputs674(row, zb)["M"][0, 0].float().cpu().numpy())
        x = noise_for(be, stored(E46, rep, shard, row["image_id"], RUN_A))
        for t in (899, 674):  # run A: plain steps 1 and 2
            x = be.student_step(row, x, t, be.student, count)
        MA.append(be.inputs449(row, x)["M"][0, 0].float().cpu().numpy())
        ids.append(int(row["image_id"]))
    root.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(root / "regions.npz", MB=np.stack(MB).astype(np.float16), MA=np.stack(MA).astype(np.float16), ids=np.array(ids))
    return dict(status="replicate_completed", replicate=rep, shard=shard, rows=len(ids), noise_verified=True)
