"""Frozen-loop boundaries, FP16, same-realization checks and preflight regressions."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator
import tempfile
import unittest
from unittest.mock import patch

import torch

from guidance_benchmark.pixart.layout.guidance import sample_path
from guidance_benchmark.pixart.layout.storage import Store
from guidance_benchmark.pixart.response.engine import validate_sampling
from guidance_benchmark.pixart.response.trajectory import (
    SCHEDULE,
    WINDOW,
    advance,
    paired,
    assert_same,
    ConsistencyError,
)
from tests.pixart.response.test_response import Scheduler, predict, objective


class PolicyRepairTests(unittest.TestCase):
    def test_fp16_and_fp32_match_frozen_guided_path(self) -> None:
        for dtype in (torch.float16, torch.float32):
            with self.subTest(dtype=dtype):
                noise = torch.linspace(-1, 1, 64).reshape(1, 4, 4, 4).to(dtype)
                expected, _ = sample_path(
                    noise,
                    Scheduler(),
                    lambda x, t, observe: (predict(x, t), None),
                    predict,
                    objective,
                    WINDOW,
                    0.06,
                )
                arrays, info = paired(
                    noise, Scheduler(), predict, objective, verify=True
                )
                reconstructed = (
                    (arrays["unguided"] + arrays["response"]).unsqueeze(0).to(dtype)
                )
                actual, _ = advance(
                    reconstructed, Scheduler(), predict, SCHEDULE[10:], objective
                )
                check = assert_same(actual, expected, "cpu_guided_reference")
                self.assertTrue(check["passed"])
                self.assertEqual(info["backwards"], 5)
                self.assertEqual(info["forwards"], 75)
                self.assertTrue(info["consistency_checks"]["continuation"]["passed"])

    def test_varying_gradients_are_not_recomputed_for_reference(self) -> None:
        calls = []

        def varying(x: torch.Tensor, t: int) -> torch.Tensor:
            calls.append(t)
            return x.mean() * (1 if len(calls) % 2 else -1)

        noise = torch.ones(1, 4, 4, 4)
        with patch(
            "guidance_benchmark.pixart.response.trajectory.sample_path",
            wraps=sample_path,
        ) as frozen:
            arrays, metadata = paired(noise, Scheduler(), predict, varying, verify=True)
        self.assertEqual(calls, list(WINDOW))
        self.assertEqual(frozen.call_count, 4)
        self.assertEqual(
            metadata["consistency_checks"]["reference"], "same_guidance_realization"
        )
        reconstructed = (arrays["unguided"] + arrays["response"]).unsqueeze(0)
        actual, _ = advance(reconstructed, Scheduler(), predict, SCHEDULE[10:], varying)
        independent, _ = sample_path(
            noise,
            Scheduler(),
            lambda x, t, observe: (predict(x, t), None),
            predict,
            varying,
            WINDOW,
            0.06,
        )
        # Same policy, a different realized gradient sequence: the former check
        # confounded this difference with a continuation implementation failure.
        with self.assertRaises(ConsistencyError):
            assert_same(actual, independent, "independent_gradient_draw")

    def test_active_conditional_observation_is_preserved(self) -> None:
        calls = []

        def conditional(
            x: torch.Tensor, t: int, observe: bool
        ) -> tuple[torch.Tensor, float | None]:
            calls.append(("conditional", t, observe))
            return predict(x, t), 0.25 if observe else None

        def unconditional(x: torch.Tensor, t: int) -> torch.Tensor:
            calls.append(("unconditional", t, False))
            return predict(x, t)

        def loss(x: torch.Tensor, t: int) -> torch.Tensor:
            calls.append(("objective", t, True))
            return objective(x, t)

        _, metadata = paired(
            torch.ones(1, 4, 4, 4),
            Scheduler(),
            predict,
            loss,
            conditional=conditional,
            unconditional=unconditional,
        )
        first = calls.index(("objective", 674, True))
        self.assertEqual(
            calls[first : first + 3],
            [
                ("objective", 674, True),
                ("conditional", 674, True),
                ("unconditional", 674, False),
            ],
        )
        self.assertEqual(
            [r["attention_after"] for r in metadata["interventions"]], [0.25] * 5
        )
        self.assertEqual(metadata["forwards"], 35)

    def test_changed_continuation_still_fails_without_widening_tolerance(self) -> None:
        class Corrupted(Scheduler):
            def __init__(self) -> None:
                self.count = 0

            def add_noise(
                self, clean: torch.Tensor, eps: torch.Tensor, times: torch.Tensor
            ) -> torch.Tensor:
                self.count += 1
                result = super().add_noise(clean, eps, times)
                # Prefix5 + control5 + guide14 =24; corruption only after the
                # true guided reference was completed, in the split continuation.
                return result + 0.1 if self.count > 24 else result

        with self.assertRaises(ConsistencyError) as caught:
            paired(torch.ones(1, 4, 4, 4), Corrupted(), predict, objective, verify=True)
        evidence = caught.exception.diagnostics
        self.assertEqual(evidence["stage"], "same_realization_continuation")
        self.assertEqual(evidence["atol"], 1e-4)
        self.assertEqual(evidence["rtol"], 1e-3)
        self.assertGreater(evidence["failed_elements"], 0)
        self.assertGreater(evidence["max_abs_error"], 0)

    def test_shape_nonfinite_and_small_real_errors_are_rejected(self) -> None:
        for a, b in (
            (torch.ones(2), torch.ones(3)),
            (torch.tensor([float("nan")]), torch.ones(1)),
            (torch.tensor([0.001]), torch.zeros(1)),
        ):
            with self.subTest(a=a, b=b), self.assertRaises(ConsistencyError):
                assert_same(a, b, "fixture_mismatch")
        good = assert_same(
            torch.tensor([0.00005]), torch.zeros(1), "within_original_tolerance"
        )
        self.assertTrue(good["passed"])

    def test_preflight_dev_failure_never_commits_success(self) -> None:
        calls = []

        class Validator:
            def validate(self, row: dict[str, Any], seed: int) -> dict[str, Any]:
                calls.append(row["image_id"])
                if row["image_id"] == 2:
                    assert_same(torch.ones(1), torch.zeros(1), "first_dev")
                return dict(passed=True)

        @contextmanager
        def factory(rows: list[dict[str, Any]]) -> Iterator[Validator]:
            yield Validator()

        with tempfile.TemporaryDirectory() as tmp:
            ledger = Store(Path(tmp), dict(fixture=True))
            with self.assertRaises(ConsistencyError):
                validate_sampling(
                    ledger,
                    [dict(image_id=1, caption_id=1)],
                    [dict(image_id=2, caption_id=2)],
                    9101,
                    9203,
                    factory,
                )
            self.assertEqual(calls, [1, 2])
            self.assertIsNone(ledger.frozen("sampler-validation"))

    def test_preflight_success_reuses_hash_validated_record(self) -> None:
        calls = []

        class Validator:
            def validate(self, row: dict[str, Any], seed: int) -> dict[str, Any]:
                calls.append(row["image_id"])
                return dict(passed=True)

        @contextmanager
        def factory(rows: list[dict[str, Any]]) -> Iterator[Validator]:
            yield Validator()

        rows = [dict(image_id=1, caption_id=1)]
        dev = [dict(image_id=2, caption_id=2)]
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Store(Path(tmp), dict(fixture=True))
            expected = validate_sampling(ledger, rows, dev, 9101, 9203, factory)
            self.assertEqual(
                validate_sampling(ledger, rows, dev, 9101, 9203, factory), expected
            )
            self.assertEqual(calls, [1, 2])
            ledger_path = Path(tmp) / "sampler-validation.json"
            ledger_path.write_text("{}")
            with self.assertRaises(ValueError):
                validate_sampling(ledger, rows, dev, 9101, 9203, factory)

    def test_runtime_persists_diagnostics_and_stops_before_bulk_collection(
        self,
    ) -> None:
        from argparse import Namespace
        import json
        from guidance_benchmark.pixart.response import run

        diagnostic = dict(
            stage="first_dev", reason="fixture", max_abs_error=0.1, atol=1e-4, rtol=1e-3
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            unit = root / "unit"
            data = root / "data"
            unit.mkdir()
            data.mkdir()
            (unit / "prompt-manifest.json").write_text('{"fixture": true}')
            (data / "manifest.json").write_text('{"fixture": true}')
            args = Namespace(root=root / "run", data=data, action="run")
            row = dict(image_id=1, caption_id=1)
            with (
                patch.object(run, "UNIT", unit),
                patch.object(run, "preflight", return_value=dict(versions={})),
                patch.object(run, "cache_path", return_value=root / "cache"),
                patch.object(run, "sources", return_value={}),
                patch.object(
                    run.torch.cuda, "get_device_name", return_value="fixture CPU"
                ),
                patch.object(
                    run.data,
                    "load",
                    side_effect=[[row], [dict(image_id=2, caption_id=2)]],
                ),
                patch.object(
                    run.engine,
                    "validate_sampling",
                    side_effect=ConsistencyError(diagnostic),
                ),
                patch.object(run.engine, "collect") as bulk,
                patch.dict("os.environ", dict(JOB_ID="fixture", NSLOTS="2")),
                self.assertRaises(ConsistencyError),
            ):
                run.execute(args, None)
            bulk.assert_not_called()
            attempt = json.loads((args.root / "run.json").read_text())["attempts"][-1]
            self.assertEqual(attempt["status"], "incomplete")
            self.assertEqual(attempt["consistency_diagnostics"], diagnostic)
