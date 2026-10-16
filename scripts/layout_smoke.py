"""Tiny synthetic pre/post layout comparison; no project data or weights are read."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import platform
from datetime import datetime, timezone
import tempfile
from pathlib import Path
from typing import Any


def module(name: str) -> Any:
    try:
        return importlib.import_module("guidance_benchmark." + name)
    except ModuleNotFoundError as error:
        if error.name != "guidance_benchmark." + name:
            raise
        track = "legacy.mnist" if name.startswith(("capacity", "mnist")) else "disk"
        if name == "cpu_budget":
            track = "core"
        return importlib.import_module("guidance_benchmark." + track + "." + name)


def main() -> None:
    budget = module("cpu_budget").configure_cpu_budget(2)
    import numpy as np
    import torch

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=["disk", "mnist"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = datetime.now(timezone.utc).isoformat()
    digest = hashlib.sha256()

    def record(value: Any) -> None:
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        if isinstance(value, np.ndarray):
            digest.update(str(value.dtype).encode())
            digest.update(str(value.shape).encode())
            digest.update(value.tobytes())
        elif isinstance(value, dict):
            for key, item in sorted(value.items()):
                if key not in (
                    "sampling_seconds",
                    "training_seconds",
                    "elapsed_seconds",
                ):
                    digest.update(key.encode())
                    record(item)
        elif isinstance(value, (tuple, list)):
            for item in value:
                record(item)
        else:
            digest.update(json.dumps(value, sort_keys=True).encode())

    if args.track == "disk":
        data, teacher, response, evaluation = (
            module(n) for n in ("data", "teacher", "response", "evaluation")
        )
        torch.manual_seed(17)
        model = teacher.VelocityUNet(base_channels=8)
        clean = torch.from_numpy(
            np.stack([data.render_disk(0.3, 0.4, 4.0), data.render_disk(0.7, 0.6, 4.0)])
        )[:, None]
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        noisy, times, target = teacher.flow_matching_batch(clean, seed=19)
        loss = (model(noisy, times) - target).square().mean()
        loss.backward()
        optimizer.step()
        targets = torch.tensor([[0.4, 0.5], [0.6, 0.5]])
        pairs = teacher.teacher_intervention_responses(
            model,
            targets=targets,
            steps=2,
            intervention_time=0.5,
            guidance_strength=2.0,
            device=torch.device("cpu"),
            seed=29,
        )
        predictor = teacher.VelocityUNet(base_channels=8, input_channels=2)
        optimizer = torch.optim.Adam(predictor.parameters(), lr=0.001)
        prediction = predictor(
            torch.stack([pairs["state"], pairs["delta"]], dim=1), torch.full((2,), 0.5)
        )
        mse = (prediction[:, 0] - pairs["response"]).square().mean()
        mse.backward()
        optimizer.step()
        predicted = response.predict_response(
            predictor, pairs["state"], pairs["delta"], 0.5, torch.device("cpu")
        )
        record(model.state_dict())
        record(predictor.state_dict())
        record(pairs)
        record(predicted)
        record(
            evaluation.evaluate_predictions(
                (pairs["unguided"] + predicted).clamp(0, 1).numpy(),
                targets.numpy(),
                np.array(["synthetic-0", "synthetic-1"]),
            )
        )
    else:
        fixture, experiment, training, unet = (
            module(n)
            for n in (
                "capacity_smoke",
                "capacity_experiment",
                "capacity_training",
                "capacity_unet",
            )
        )
        inputs = fixture.synthetic_inputs()
        with tempfile.TemporaryDirectory(prefix="grmd-layout-smoke-") as temporary:
            root = Path(temporary)
            spec = root / "spec.md"
            spec.write_text("synthetic layout-equivalence fixture")
            report = experiment.run_capacity(
                inputs,
                root=root / "pipeline",
                report_path=root / "report.json",
                spec=spec,
                architecture=unet.UNetConfig(
                    base_channels=8, multipliers=(1, 2), blocks_per_level=1
                ),
                training=training.TrainingConfig(
                    epochs=1,
                    milestones=(1,),
                    batch_size=10,
                    warmup_steps=3,
                    diffusion_steps=10,
                ),
                sampler_grid={"flow": (2,), "diffusion": (2,)},
                device=torch.device("cpu"),
            )
            record(report["status"])
            record(report["development"])
            for family in ("flow", "diffusion"):
                state = torch.load(
                    root / "pipeline" / "models" / f"{family}-recovery.pt",
                    weights_only=True,
                )
                for key in (
                    "model",
                    "ema",
                    "history",
                    "torch_rng",
                    "noise_rng",
                    "loader_rng",
                ):
                    record(state[key])
            for path in sorted((root / "pipeline" / "units").glob("*.npz")):
                with np.load(path, allow_pickle=False) as saved:
                    record({key: saved[key] for key in saved.files})
    args.output.write_text(
        json.dumps(
            {
                "track": args.track,
                "numerical_sha256": digest.hexdigest(),
                "cpu_budget": budget,
                "torch_threads": torch.get_num_threads(),
                "torch_interop_threads": torch.get_num_interop_threads(),
                "synthetic_only": True,
                "started_at": started,
                "ended_at": datetime.now(timezone.utc).isoformat(),
                "software": {
                    "python": platform.python_version(),
                    "torch": str(torch.__version__),
                    "numpy": np.__version__,
                },
                "seeds": {"model": 17, "flow_batch": 19, "teacher_noise": 29}
                if args.track == "disk"
                else {
                    "data": 2026,
                    "classifier": 1007,
                    "initialization": 301,
                    "loader": 313,
                    "noise_rf": 307,
                    "noise_ddpm": 311,
                    "generation": 131,
                    "target": 1201,
                },
                "device": "cpu",
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
