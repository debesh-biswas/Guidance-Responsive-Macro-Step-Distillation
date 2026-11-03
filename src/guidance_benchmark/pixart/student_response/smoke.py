"""Tiny deterministic synthetic end-to-end check; no pretrained model calls."""

from __future__ import annotations
import argparse
from pathlib import Path
from types import SimpleNamespace
from typing import Any
import numpy as np
import torch
from guidance_benchmark.core.io import _atomic_json
from guidance_benchmark.pixart.response.storage import Artifacts
from guidance_benchmark.pixart.response.protocol import inputs, scalar_fit
from guidance_benchmark.pixart.response.model import ResponseNet, parameter_count
from guidance_benchmark.pixart.layout.storage import Store
from guidance_benchmark.pixart.student_response.core import (
    student_path,
    teacher_pair,
    fit,
    compare_state,
)


class SyntheticScheduler:
    alphas_cumprod = torch.linspace(0.999, 0.01, 1000)
    config = SimpleNamespace(prediction_type="epsilon")

    def add_noise(
        self, clean: torch.Tensor, eps: torch.Tensor, times: torch.Tensor
    ) -> torch.Tensor:
        a = self.alphas_cumprod[times].reshape(-1, 1, 1, 1)
        return a.sqrt() * clean + (1 - a).sqrt() * eps


def smoke(root: Path) -> dict[str, Any]:
    scheduler = SyntheticScheduler()

    def predict(x: torch.Tensor, t: int) -> torch.Tensor:
        return x * 0.03

    def objective(x: torch.Tensor, t: int) -> torch.Tensor:
        return x.float().square().mean()

    noise = torch.linspace(-1, 1, 64).reshape(1, 4, 4, 4).half()
    state = student_path(noise, scheduler, predict, (899,))
    endpoint = student_path(state, scheduler, predict, (674,))
    pair, _ = teacher_pair(state, scheduler, predict, objective)
    cfg = dict(
        channels=8,
        blocks=1,
        adapter_seed=9703,
        epochs=2,
        batch=2,
        lr=2e-4,
        weight_decay=0.01,
        clip=1.0,
    )
    fp = dict(synthetic=True, config=cfg)
    full = fit(Artifacts(root / "full", fp), cfg, [pair] * 2, [pair], "cpu")
    resume = Artifacts(root / "recovery", fp)
    fit(resume, cfg, [pair] * 2, [pair], "cpu", until=1)
    recovered = fit(resume, cfg, [pair] * 2, [pair], "cpu")
    compare_state(full, recovered)
    model = ResponseNet(8, 1)
    model.load_state_dict(full["model"])
    model.eval()
    with torch.no_grad():
        pred = model(torch.from_numpy(inputs(pair)).unsqueeze(0))[0].numpy()
    alpha = scalar_fit([pair] * 2)
    images = Store(root / "images", fp)
    corrections = dict(
        unguided=np.zeros_like(pred),
        identity=pair["delta"],
        scalar=alpha * pair["delta"],
        learned=pred,
        transport_oracle=pair["response"],
    )
    for method, change in corrections.items():
        final = student_path(
            (endpoint + torch.from_numpy(change).unsqueeze(0)).half(),
            scheduler,
            predict,
            (449, 224),
        )
        pixels = (
            ((final[0, :3].float().clamp(-1, 1) + 1) * 127.5)
            .byte()
            .permute(1, 2, 0)
            .numpy()
        )
        images.generated(
            method,
            pixels,
            dict(valid=True, synthetic=True, _latent=final[0].float().numpy()),
        )
        assert images.load(method, "generated")["synthetic"]
    result = dict(
        status="passed",
        synthetic_only=True,
        images=len(corrections),
        recovery=True,
        epochs=2,
        formal_response_parameters=parameter_count(),
    )
    _atomic_json(result, root / "report.json")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    smoke(args.output)
