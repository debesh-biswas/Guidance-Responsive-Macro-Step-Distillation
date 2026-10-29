"""Tiny persisted CPU fixture, never a pretrained/student quality experiment."""

from __future__ import annotations
from pathlib import Path
from types import SimpleNamespace
from typing import Any
import numpy as np
import torch
from guidance_benchmark.core.io import _atomic_json
from guidance_benchmark.pixart.layout.storage import Store
from guidance_benchmark.pixart.student.conditioning import ConditioningStore
from guidance_benchmark.pixart.student.runtime import StudentRuntime, GracefulStop
from guidance_benchmark.pixart.student.controls import (
    collect_units,
    report_units,
    TEACHER_METHODS,
)


def smoke(root: Path) -> dict[str, Any]:
    if any(root.iterdir()) if root.exists() else False:
        raise ValueError("fresh CPU fixture root required")
    root.mkdir(parents=True, exist_ok=True)
    fp = dict(
        unit="E12-cpu-fixture",
        seed=9601,
        iterations=4,
        checkpoint_interval=2,
        soft_stop_seconds=3600,
    )

    def context() -> dict[str, Any]:
        torch.manual_seed(19)
        models = {name: torch.nn.Linear(2, 1) for name in ("unet", "unet_fake")}
        opts = {
            name: torch.optim.AdamW(models[key].parameters(), lr=0.001)
            for name, key in [("optimizer", "unet"), ("optimizer_d", "unet_fake")]
        }
        return (
            models
            | opts
            | dict(
                accelerator=SimpleNamespace(
                    device=torch.device("cpu"),
                    scaler=None,
                    unwrap_model=lambda value: value,
                ),
                lr_scheduler=torch.optim.lr_scheduler.ConstantLR(
                    opts["optimizer"], factor=1.0, total_iters=4
                ),
            )
        )

    def optimize(ctx: dict[str, Any], runtime: StudentRuntime) -> None:
        for step, _ in runtime.batches(range(4)):
            losses = []
            for model, opt in [("unet", "optimizer"), ("unet_fake", "optimizer_d")]:
                loss = ctx[model](torch.randn(2, 2)).square().mean()
                loss.backward()
                ctx[opt].step()
                ctx[opt].zero_grad()
                losses.append(loss)
            ctx["lr_scheduler"].step()
            runtime.completed(
                step + 1,
                dict(
                    loss_score=losses[1],
                    loss_instruct=losses[0],
                    loss_nsp=torch.tensor(0.0),
                ),
            )

    ctx = context()
    runtime = StudentRuntime(ctx, root / "training", fp)
    runtime.stop_step = 2
    try:
        optimize(ctx, runtime)
    except GracefulStop:
        pass
    ctx = context()
    runtime = StudentRuntime(ctx, root / "training", fp)
    optimize(ctx, runtime)
    assert runtime.checkpoint.latest()["step"] == 4
    with ConditioningStore(root / "conditioning.sqlite", fp, shape=(2, 3)) as store:
        store.put("fixture", np.ones((2, 3), np.float16))
        store.mark_complete(1)
        store.require_complete()
    rows = [
        dict(
            image_id=i,
            caption_id=i,
            category="sandwich",
            category_id=1,
            prompt="A sandwich.",
            box_xyxy_512=[0.0, 0.0, 128.0, 128.0],
        )
        for i in (1, 2)
    ]

    def generate(
        row: dict[str, Any], seed: int, guided: bool, trace: bool
    ) -> tuple[np.ndarray, dict[str, Any]]:
        with torch.no_grad():
            level = int(torch.sigmoid(ctx["unet"](torch.ones(1, 2)))[0, 0] * 255)
        return np.full((8, 8, 3), level, np.uint8), dict(
            valid=True, initial_noise_sha256=str(seed), end_to_end_seconds=0.001
        )

    def evaluate(
        image: np.ndarray, row: dict[str, Any]
    ) -> tuple[dict[str, Any], np.ndarray]:
        return dict(csr=True, clip=0.3), np.array([row["image_id"], 1.0], np.float32)

    ledger = Store(root / "images", fp)
    collect_units(
        ledger,
        rows,
        [9203],
        TEACHER_METHODS,
        generate,
        evaluate,
        lambda image, row: 0.3,
    )
    report = report_units(ledger, rows, [9203], TEACHER_METHODS, ledger)
    before = len(list((root / "images/units").rglob("*.png")))
    collect_units(
        ledger,
        rows,
        [9203],
        TEACHER_METHODS,
        lambda *args: (_ for _ in ()).throw(AssertionError("duplicate generation")),
        evaluate,
        lambda image, row: 0.3,
    )
    assert report == report_units(ledger, rows, [9203], TEACHER_METHODS, ledger)
    result = dict(
        status="cpu_fixture_passed",
        real_models_called=False,
        real_data_read=False,
        images=before,
        iterations=4,
        resume_verified=True,
        cache_idempotency=True,
        report=report,
    )
    _atomic_json(result, root / "smoke.json")
    return result
