"""Tiny synthetic CPU end-to-end fixture; never loads pretrained assets or prompts."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from guidance_benchmark.pixart.layout.storage import Store
from guidance_benchmark.pixart.response import engine
from guidance_benchmark.pixart.response.protocol import config
from guidance_benchmark.pixart.response.storage import Artifacts


class Stub:
    def collect(
        self, row: dict[str, Any], seed: int
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        state = np.random.default_rng(seed).normal(size=(4, 8, 8)).astype(np.float32)
        return dict(
            state=state,
            delta=np.full_like(state, 0.01),
            unguided=np.zeros_like(state),
            response=0.2 + 0.03 * state,
        ), dict(pair_seconds=0, forwards=35, backwards=5)

    def finish(
        self, row: dict[str, Any], endpoint: np.ndarray
    ) -> tuple[np.ndarray, dict[str, Any]]:
        return np.full(
            (8, 8, 3), 255 if endpoint.mean() > 0.1 else 0, dtype=np.uint8
        ), dict(forwards=20, backwards=0)

    def generate(
        self, row: dict[str, Any], seed: int, arm: Any
    ) -> tuple[np.ndarray, dict[str, Any]]:
        return np.zeros((8, 8, 3), dtype=np.uint8), dict(forwards=40, backwards=0)

    def evaluate(
        self, image: np.ndarray, row: dict[str, Any]
    ) -> tuple[dict[str, Any], np.ndarray]:
        return dict(csr=int(image.mean() > 128), clip=0.8), np.zeros(
            4, dtype=np.float32
        )


@contextmanager
def generator(rows: list[dict[str, Any]]) -> Iterator[Stub]:
    yield Stub()


@contextmanager
def evaluator() -> Iterator[Stub]:
    yield Stub()


def smoke(root: Path) -> dict[str, Any]:
    cfg = dict(config(), channels=8, blocks=1, epochs=2, batch=2)
    store = Artifacts(
        root / "artifacts", dict(fixture="E11_SYNTHETIC_ONLY", config=cfg)
    )
    ledger = Store(root / "images", store.fingerprint)
    rows = [
        dict(
            image_id=i,
            caption_id=i,
            prompt="synthetic cat",
            category="cat",
            category_id=17,
            box_xyxy_512=[0, 0, 256, 256],
        )
        for i in range(2)
    ]
    training = engine.collect(store, ledger, "train", rows, (1, 2, 3), generator)
    dev = engine.collect(store, ledger, "development", rows, (4, 5, 6), generator)
    chosen = engine.candidate(store, ledger, training, dev, cfg, "cpu")
    thresholds = dict(status="completed", gain=0.1, kid_allowance=0.01)
    report = engine.evaluate(
        store,
        ledger,
        "development",
        rows,
        (4, 5, 6),
        dev,
        chosen,
        cfg,
        thresholds,
        generator,
        evaluator,
        "cpu",
    )
    if report["status"] != "development_response_failed":
        raise AssertionError("tiny fixture must stop on a failed response gate")
    engine.write_report(root, report)
    repeated = engine.candidate(store, ledger, training, dev, cfg, "cpu")
    if repeated != chosen:
        raise AssertionError("resume changed immutable candidate")
    again = engine.evaluate(
        store,
        ledger,
        "development",
        rows,
        (4, 5, 6),
        dev,
        chosen,
        cfg,
        thresholds,
        generator,
        evaluator,
        "cpu",
    )
    if again != report:
        raise AssertionError("cached evaluation changed")
    try:
        engine.authorize(root, "", "")
    except PermissionError:
        pass
    else:
        raise AssertionError("confirmation opened without approval")
    return dict(
        status="stub_smoke_passed",
        real_models_called=False,
        real_data_opened=False,
        synthetic_pairs=len(training) + len(dev),
        images=36,
        model_epochs=2,
        resume_verified=True,
        confirmation_blocked=True,
        result=report["status"],
    )
