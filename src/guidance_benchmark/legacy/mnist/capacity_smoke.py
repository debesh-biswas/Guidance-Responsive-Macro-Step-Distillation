"""Tiny synthetic CPU smoke and explicitly conditional E8 compute estimate."""

from __future__ import annotations

import argparse
import hashlib
import logging
import platform
import tempfile
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from guidance_benchmark.core.io import _atomic_json
from guidance_benchmark.legacy.mnist.capacity_experiment import (
    FrozenInputs,
    run_capacity,
    source_hashes,
    verify_legacy_paths,
)
from guidance_benchmark.legacy.mnist.capacity_training import (
    TrainingConfig,
    train_teacher,
)
from guidance_benchmark.legacy.mnist.capacity_unet import (
    CapacityUNet,
    UNetConfig,
    parameter_count,
)
from guidance_benchmark.core.cpu_budget import configure_cpu_budget
from guidance_benchmark.legacy.mnist.mnist import MnistConfig, make_model


def synthetic_inputs() -> FrozenInputs:
    """No real datasets/classifier weights are touched by this smoke fixture."""
    config = MnistConfig(
        classifier_epochs=1,
        teacher_epochs=1,
        batch_size=10,
        base_channels=8,
        guidance_width=8,
        evaluator_width=16,
        steps=2,
        diffusion_steps=10,
        reference_per_class=1,
        development_count=10,
        confirmation_count=10,
        development_seeds=(131,),
        confirmation_seeds=(163, 167, 173),
        guidance_times=(0.5,),
        strengths=(0.005,),
        minimum_accuracy=0,
        minimum_quality=0,
        minimum_class_fraction=0,
        csr_gain=0,
        quality_margin=1,
    )
    rng = np.random.default_rng(2026)

    def partition(offset: int) -> dict[str, np.ndarray]:
        return {
            "images": rng.integers(0, 256, (10, 28, 28), dtype=np.uint8),
            "labels": np.arange(10),
            "original_indices": np.arange(offset, offset + 10),
        }

    train, development = partition(0), partition(10)
    torch.manual_seed(1007)
    guidance = make_model("guidance", config, torch.device("cpu"))
    evaluator = make_model("evaluator", config, torch.device("cpu"))

    def forbidden_confirmation() -> dict[str, np.ndarray]:
        raise AssertionError("smoke must stop before confirmation")

    provenance = {
        "synthetic": True,
        "data_seed": 2026,
        "classifier_seed": 1007,
        "train_sha256": hashlib.sha256(train["images"].tobytes()).hexdigest(),
    }
    return FrozenInputs(
        train,
        development,
        guidance,
        evaluator,
        0.0,
        config,
        np.arange(10),
        provenance,
        forbidden_confirmation,
    )


def smoke(output: Path) -> dict[str, Any]:
    device = torch.device("cpu")
    budget = configure_cpu_budget(2)
    torch.set_num_threads(budget["cores"])
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    verify_legacy_paths(Path("experiments/E8-mnist-capacity-teacher/frozen_paths.json"))
    inputs = synthetic_inputs()
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="grmd-e8-smoke-") as directory:
        root = Path(directory)
        spec = Path("experiments/E8-mnist-capacity-teacher/spec.md")
        arguments = dict(
            root=root / "pipeline",
            report_path=root / "smoke.json",
            spec=spec,
            architecture=UNetConfig(
                base_channels=8, multipliers=(1, 2), blocks_per_level=1
            ),
            training=TrainingConfig(
                epochs=1,
                milestones=(1,),
                batch_size=10,
                warmup_steps=3,
                diffusion_steps=10,
            ),
            sampler_grid={"flow": (2, 4), "diffusion": (2, 4)},
            device=device,
        )
        report = run_capacity(inputs, **arguments)
        cached = run_capacity(inputs, **arguments)
        if (
            report["development"] != cached["development"]
            or report["status"] != "awaiting_confirmation_approval"
        ):
            raise AssertionError("smoke pipeline/resume/approval mismatch")
        timings = {}
        # Only four synthetic images/family and one epoch; full architecture, tiny batch.
        for family in ("flow", "diffusion"):
            config = TrainingConfig(
                epochs=1, milestones=(1,), batch_size=2, warmup_steps=2
            )
            metadata = train_teacher(
                family,
                inputs.train["images"][:4],
                inputs.development["images"][:4],
                root=root / "benchmark",
                architecture=UNetConfig(),
                config=config,
                provenance={"synthetic_cpu_benchmark": True},
                device=device,
            )
            epoch = metadata["history"][0]
            model = CapacityUNet().eval()
            raw, times = torch.zeros(2, 1, 32, 32), torch.tensor([0.25, 0.75])
            with torch.no_grad():
                model(raw, times)
                begin = time.perf_counter()
                for _ in range(3):
                    model(raw, times)
                forward_seconds = time.perf_counter() - begin
            timings[family] = {
                "training_configuration": asdict(config),
                "training_examples": 4,
                "training_seconds": epoch["training_seconds"],
                "training_examples_per_second": 4 / epoch["training_seconds"],
                "forward_examples": 6,
                "forward_seconds": forward_seconds,
                "forward_examples_per_second": 6 / forward_seconds,
                "benchmark_batch": 2,
                "architecture": asdict(UNetConfig()),
            }
        estimates = {}
        for family, sampler_steps, max_steps in (
            ("flow", (50, 100), 100),
            ("diffusion", (50, 100, 250), 250),
        ):
            train_rate = timings[family]["training_examples_per_second"]
            forward_rate = timings[family]["forward_examples_per_second"]
            work = {
                "train_examples": 50000 * 100,
                "validation_forward_examples": 5000 * 100,
                "dev_unguided_forward_examples": 3 * 500 * 3 * sum(sampler_steps),
                "dev_guided_forward_examples": 12 * 500 * 3 * (max_steps + 1),
                "dev_guided_backward_equivalent_examples": 12 * 500 * 3,
                "confirmation_forward_examples": 1000 * 3 * (2 * max_steps + 1),
                "confirmation_backward_equivalent_examples": 1000 * 3,
            }
            train_hours = work["train_examples"] / train_rate / 3600
            dev_hours = (
                (
                    work["validation_forward_examples"]
                    + work["dev_unguided_forward_examples"]
                    + work["dev_guided_forward_examples"]
                )
                / forward_rate
                + work["dev_guided_backward_equivalent_examples"] / train_rate
            ) / 3600
            confirmation_hours = (
                work["confirmation_forward_examples"] / forward_rate
                + work["confirmation_backward_equivalent_examples"] / train_rate
            ) / 3600
            estimates[family] = {
                "work": work,
                "cpu_training_hours_extrapolated": train_hours,
                "cpu_validation_dev_hours_extrapolated": dev_hours,
                "cpu_confirmation_hours_extrapolated": confirmation_hours,
                "conditional_gpu_hours_dev_10_to_50x": [
                    (train_hours + dev_hours) * 1.25 / 50,
                    (train_hours + dev_hours) * 1.25 / 10,
                ],
                "conditional_gpu_hours_confirmation_10_to_50x": [
                    confirmation_hours * 1.25 / 50,
                    confirmation_hours * 1.25 / 10,
                ],
            }
        total = [
            sum(
                item["conditional_gpu_hours_dev_10_to_50x"][i]
                for item in estimates.values()
            )
            for i in range(2)
        ]
        payload = {
            "git_commit": report["git_commit"],
            "git_dirty": report["git_dirty"],
            "hostname": report["hostname"],
            "started_at": report["started_at"],
            "ended_at": datetime.now(timezone.utc).isoformat(),
            "pipeline_provenance": report["provenance"],
            "synthetic_only": True,
            "device": "cpu",
            "threads": torch.get_num_threads(),
            "cpu_budget": budget,
            "torch_interop_threads": torch.get_num_interop_threads(),
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "machine": platform.machine(),
            "parameter_count": parameter_count(),
            "pipeline_status": report["status"],
            "pipeline_cached_resume": True,
            "real_archives_opened": False,
            "formal_jobs_submitted": False,
            "training_timings": timings,
            "estimates": estimates,
            "conditional_gpu_hours_dev_total": total,
            "assumptions": [
                "GPU throughput is NOT measured. 10–50x CPU throughput is an explicit planning assumption, not evidence.",
                "Linear tiny-batch extrapolation does not measure batch-128 scaling, VRAM use, or hardware-specific kernels.",
                "Worst-case guidance for both families; add 25% allowance for classifier, checkpoint and host overhead (unmeasured).",
                "Four-hour script cap may require approved validated resumes; estimate is not a guaranteed upper bound.",
                "Confirmation is conditional and excluded from dev total; no real confirmation access authorized.",
            ],
            "sources": source_hashes()
            | {
                "capacity_smoke": hashlib.sha256(
                    Path(__file__).read_bytes()
                ).hexdigest()
            },
            "elapsed_seconds": time.perf_counter() - start,
        }
    _atomic_json(payload, output)
    lines = [
        "# E8 synthetic CPU smoke and planning estimate",
        "",
        f"Exact default parameters: **{payload['parameter_count']:,}**.",
        f"Tiny end-to-end status: `{payload['pipeline_status']}`; cached resume identical.",
        "Two families, synthetic images/random fixture classifiers only. No real data/weights/confirmation/test reads or SCC jobs.",
        "",
        "| Family | CPU train examples/s | CPU forward examples/s | Conditional GPU-hours through dev (10–50x assumption) |",
        "|---|---|---|---|",
    ]
    for family, timing in timings.items():
        bounds = estimates[family]["conditional_gpu_hours_dev_10_to_50x"]
        lines.append(
            f"| {family} | {timing['training_examples_per_second']:.3f} | {timing['forward_examples_per_second']:.3f} | {bounds[0]:.2f}–{bounds[1]:.2f} |"
        )
    lines += [
        "",
        f"Both-family conditional dev total: **{total[0]:.2f}–{total[1]:.2f} GPU-hours**.",
        "",
    ]
    lines += ["- " + text for text in payload["assumptions"]]
    lines += [
        "",
        "No GPU benchmark or formal scientific result is claimed. Unit tests separately exercise synthetic approved confirmation.",
        "",
    ]
    output.with_suffix(".md").write_text("\n".join(lines))
    return payload


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/E8-mnist-capacity-teacher/smoke.json"),
    )
    args = parser.parse_args()
    smoke(args.output)


if __name__ == "__main__":
    main()
