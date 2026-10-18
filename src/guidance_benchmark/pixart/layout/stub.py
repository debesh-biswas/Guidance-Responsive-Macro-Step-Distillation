"""Synthetic CPU-only end-to-end fixture; no real prompts, weights or archives."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from guidance_benchmark.pixart.annotations import digest
from guidance_benchmark.pixart.layout.engine import Phase, development, confirmation
from guidance_benchmark.pixart.layout.protocol import Arm, arms, arm_named
from guidance_benchmark.pixart.layout.storage import Store


class Stub:
    def generate(
        self, row: dict[str, Any], seed: int, arm: Arm
    ) -> tuple[np.ndarray, dict[str, Any]]:
        pixels = np.full(
            (8, 8, 3), 255 if arm.family != "unguided" else 0, dtype=np.uint8
        )
        return pixels, dict(
            end_to_end_seconds=1.0,
            backwards=len(arm.times),
            token_invalid=False,
            _latent=np.zeros((1, 2, 2), dtype=np.float32),
        )

    def evaluate(
        self, image: np.ndarray, row: dict[str, Any]
    ) -> tuple[dict[str, Any], np.ndarray]:
        return dict(csr=int(image.mean() > 128), clip=0.8), np.zeros(
            2048, dtype=np.float32
        )


@contextmanager
def generator(rows: list[dict[str, Any]]) -> Iterator[Stub]:
    yield Stub()


@contextmanager
def evaluator() -> Iterator[Stub]:
    yield Stub()


def phases() -> tuple[Phase, Phase]:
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
    return Phase("calibration", rows, (1, 2, 3), (arms()[0],)), Phase(
        "selection", rows, (1, 2, 3), arms()
    )


def smoke(root: Path) -> dict[str, Any]:
    store = Store(
        root, dict(protocol="E10_STUB_ONLY", grid=[a.record() for a in arms()])
    )
    calibration, selection = phases()
    result = development(store, calibration, selection, generator, evaluator)
    if (
        result["status"] != "awaiting_confirmation_approval"
        or len(result["grid"]) != 33
    ):
        raise AssertionError("stub development outcome")

    # Confirm only synthetic rows, with an explicit fixture-only approval token.
    def loader() -> Phase:
        return Phase(
            "confirmation",
            selection.rows,
            (4, 5, 6),
            (arms()[0], arm_named(result["selected"]["name"])),
        )

    confirmed = confirmation(
        store,
        "synthetic-fixture-only",
        digest(root / "selection.json"),
        loader,
        generator,
        evaluator,
    )
    if confirmed["status"] != "hidden_intervention_viable":
        raise AssertionError("stub confirmation outcome")
    reused = development(store, calibration, selection, generator, evaluator)
    if reused != result:
        raise AssertionError("resume changed selection")
    return dict(
        status="stub_smoke_passed",
        arms=len(result["grid"]),
        units=len(list((root / "units").rglob("*.scored.commit.json"))),
        real_models_called=False,
        real_data_opened=False,
        resume_verified=True,
    )
