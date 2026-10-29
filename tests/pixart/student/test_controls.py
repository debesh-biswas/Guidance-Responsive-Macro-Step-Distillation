from __future__ import annotations
import importlib
import tempfile
import unittest
from pathlib import Path
import numpy as np
from guidance_benchmark.pixart.layout.storage import Store
from guidance_benchmark.pixart.layout.guidance import AlgorithmFailure


class ControlTests(unittest.TestCase):
    def test_paired_inputs_failure_denominators_and_resume(self) -> None:
        m = importlib.import_module("guidance_benchmark.pixart.student.controls")
        rows = [
            dict(
                prompt="A sandwich.",
                category="sandwich",
                category_id=1,
                image_id=i,
                caption_id=i,
                box_xyxy_512=[0.0, 0.0, 100.0, 100.0],
            )
            for i in (1, 2)
        ]
        calls = []

        def generate(row: dict, seed: int, guided: bool, trace: bool) -> tuple:
            calls.append((row["prompt"], seed, guided, trace))
            if guided and row["image_id"] == 2:
                raise AlgorithmFailure("fixture_failure")
            return np.zeros((4, 4, 3), dtype=np.uint8), dict(
                valid=True,
                initial_noise_sha256=str(seed),
                token_invalid=False,
                end_to_end_seconds=0.2,
            )

        def evaluate(image: np.ndarray, row: dict) -> tuple:
            self.assertEqual(row["prompt"], "A sandwich.")
            return dict(csr=True, clip=0.3), np.array(
                [row["image_id"], 1.0], dtype=np.float32
            )

        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp), dict(unit="fixture"))
            m.collect_units(
                store,
                rows,
                [9203],
                m.TEACHER_METHODS,
                generate,
                evaluate,
                lambda image, row: 0.4,
            )
            before = len(calls)
            m.collect_units(
                store,
                rows,
                [9203],
                m.TEACHER_METHODS,
                generate,
                evaluate,
                lambda image, row: 0.4,
            )
            self.assertEqual(len(calls), before)
            report = m.report_units(store, rows, [9203], m.TEACHER_METHODS, store)
            row = report["methods"]["original_guided"]["per_seed"][0]
            self.assertEqual(row["requested"], 2)
            self.assertEqual(row["failures"], 1)
            self.assertEqual(row["csr"], 0.5)
            self.assertIsNone(row["clip"])
            self.assertEqual(calls[0][1], calls[1][1])
            self.assertTrue(any("Place the sandwich" in c[0] for c in calls))

    def test_worker_command_uses_original_teacher_and_fixed_budget(self) -> None:
        p = importlib.import_module("guidance_benchmark.pixart.student.protocol")
        m = importlib.import_module("guidance_benchmark.pixart.student.train")
        cfg = p.config()
        cmd = m.command(
            cfg, "original", "tiny", Path("train.jsonl"), Path("out"), 9601, "tdm", 2000
        )
        self.assertEqual(
            cmd[cmd.index("--pretrained_model_name_or_path") + 1], "original"
        )
        self.assertEqual(cmd[cmd.index("--lambda_nsp") + 1], "0.0")
        self.assertEqual(cmd[cmd.index("--max_train_steps") + 1], "2000")
        self.assertNotIn("--resume_from_checkpoint", cmd)
        self.assertNotIn("--use_ema", cmd)

    def test_nested_resume_state_rejects_corruption(self) -> None:
        m = importlib.import_module("guidance_benchmark.pixart.student.train")
        import torch

        m.compare_states(dict(x=torch.tensor([1.0])), dict(x=torch.tensor([1.0])))
        with self.assertRaises(AssertionError):
            m.compare_states(dict(x=torch.tensor([1.0])), dict(x=torch.tensor([2.0])))

    def test_nonfinite_evaluator_is_saved_as_failed_item(self) -> None:
        m = importlib.import_module("guidance_benchmark.pixart.student.controls")
        row = dict(
            prompt="A sandwich.",
            category="sandwich",
            image_id=1,
            caption_id=1,
            box_xyxy_512=[0.0, 0.0, 100.0, 100.0],
        )
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp), dict(unit="fixture"))
            m.collect_units(
                store,
                [row],
                [9203],
                ("original",),
                lambda *args: (
                    np.zeros((4, 4, 3), np.uint8),
                    dict(valid=True, initial_noise_sha256="same"),
                ),
                lambda *args: (dict(csr=True, clip=float("nan")), np.ones(2)),
                lambda *args: 0.3,
            )
            saved = store.load("9203/1/original", "scored")
            self.assertFalse(saved["valid"])
