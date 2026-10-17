"""CPU-only pinned-upstream startup check; abort before every pretrained load."""

from __future__ import annotations

import argparse
import importlib.metadata
import os
import sys
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import patch

from guidance_benchmark.pixart.adapter import SCRIPT_SHA
from guidance_benchmark.pixart.annotations import digest
from guidance_benchmark.pixart.smoke import atomic, namespace, now


def check(output: Path) -> None:
    import torch
    from accelerate import Accelerator
    from transformers import T5EncoderModel

    if torch.get_num_threads() > 2 or torch.get_num_interop_threads() != 1:
        raise ValueError("run with scripts/e8_cpu_guard.py --cores 2")

    class BeforeModelLoad(Exception):
        pass

    class BoundaryHooks:
        calls = 0

        def load_encoder(self, factory: object, model: str, **kwargs: object) -> None:
            self.calls += 1
            raise BeforeModelLoad()

    hooks = BoundaryHooks()
    values = namespace(hooks)
    instances = []

    def cpu_accelerator(**kwargs: Any) -> Accelerator:
        if kwargs["log_with"] is not None:
            raise AssertionError("disabled tracking was not normalized to None")
        accelerator = Accelerator(cpu=True, **kwargs)
        if accelerator.device.type != "cpu" or accelerator.trackers:
            raise AssertionError("bootstrap must stay on CPU without trackers")
        instances.append(accelerator)
        return accelerator

    with tempfile.TemporaryDirectory(prefix="m2-bootstrap-") as temporary:
        command = [
            "train_gad_distillation.py",
            "--pretrained_model_name_or_path",
            "never-load-model",
            "--output_dir",
            str(Path(temporary) / "upstream"),
            "--report_to",
            "none",
            "--mixed_precision",
            "fp16",
            "--seed",
            "5101",
            "--max_train_steps",
            "20",
            "--train_batch_size",
            "64",
            "--learning_rate",
            "2e-5",
            "--adam_beta1",
            ".9",
            "--adam_beta2",
            ".999",
            "--total_steps",
            "900",
            "--cfg",
            "4.5",
            "--nsp_epsilon",
            ".01",
            "--use_huber",
            "--use_separate",
        ]
        with (
            patch.dict(values, Accelerator=cpu_accelerator),
            patch.object(sys, "argv", command),
            patch.dict(
                os.environ,
                HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1",
                HF_DATASETS_OFFLINE="1",
            ),
            patch.object(
                T5EncoderModel,
                "from_pretrained",
                side_effect=AssertionError("model loading forbidden"),
            ) as model_loader,
        ):
            try:
                values["main"]()
            except BeforeModelLoad:
                pass
            else:
                raise AssertionError(
                    "upstream did not reach the model-loading boundary"
                )
            model_loader.assert_not_called()
        if hooks.calls != 1 or len(instances) != 1:
            raise AssertionError(
                "expected one initialized accelerator and one boundary"
            )
        instances[0].init_trackers("m2-offline-bootstrap", config={"seed": 5101})
        if instances[0].trackers:
            raise AssertionError("disabled tracker initialized an external service")
        instances[0].end_training()
    atomic(
        dict(
            status="passed",
            recorded_at=now(),
            device="cpu",
            report_to="none",
            log_with=None,
            bootstrap_reached_pretrained_boundary=True,
            pretrained_load_calls=0,
            external_trackers=0,
            training_updates=0,
            cpu_threads=torch.get_num_threads(),
            interop_threads=torch.get_num_interop_threads(),
            upstream_sha256=SCRIPT_SHA,
            source_sha256={
                str(p): digest(p)
                for p in (
                    Path(__file__),
                    Path("src/guidance_benchmark/pixart/adapter.py"),
                )
            },
            versions={
                name: importlib.metadata.version(name)
                for name in ("torch", "accelerate", "diffusers", "transformers")
            },
        ),
        output,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("runs/m2-bootstrap-check.json")
    )
    args = parser.parse_args()
    check(args.output)


if __name__ == "__main__":
    main()
