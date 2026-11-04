"""E15 frozen-adapter diagnostics: geometry, ablations, integrity and recovery."""

from __future__ import annotations
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np


class ResponseDiagnosticTests(unittest.TestCase):
    def test_metrics_distinguish_magnitude_direction_and_box_errors(self) -> None:
        from guidance_benchmark.pixart.response_diagnostic import measure

        target = np.ones((4, 2, 2), np.float32)
        mask = np.array([[1, 0], [1, 0]], float)
        result = measure(2 * target, target, mask)
        self.assertEqual(result["norm_ratio"], 2)
        self.assertEqual(result["cosine"], 1)
        self.assertEqual(result["projection_gain"], 2)
        self.assertEqual(result["mse"], 1)
        result = measure(-target, target, mask)
        self.assertEqual(result["cosine"], -1)
        prediction = target.copy()
        prediction[:, :, 0] += 2
        result = measure(prediction, target, mask)
        self.assertEqual(result["box_mse"], 4)
        self.assertEqual(result["background_mse"], 0)
        with self.assertRaises(ValueError):
            measure(np.full_like(target, np.nan), target, mask)

    def test_fractional_boxes_preserve_small_regions_and_undefined_norms(self) -> None:
        from guidance_benchmark.pixart.response_diagnostic import (
            fractional_mask,
            measure,
        )

        mask = fractional_mask([0, 0, 128, 512], 2)
        np.testing.assert_array_equal(mask, np.array([[0.5, 0], [0.5, 0]]))
        zero = np.zeros((4, 2, 2), np.float32)
        result = measure(zero, zero, mask)
        self.assertIsNone(result["cosine"])
        self.assertIsNone(result["norm_ratio"])
        self.assertEqual(result["mse"], 0)
        result = measure(zero, np.ones_like(zero), np.ones((2, 2)))
        self.assertIsNone(result["background_mse"])
        with self.assertRaises(ValueError):
            fractional_mask([100, 0, 0, 20], 2)

    def test_evaluate_uses_normmatched_shuffle_and_rejects_wrong_replay(self) -> None:
        from guidance_benchmark.pixart.response_diagnostic import evaluate_case

        z = np.ones((4, 2, 2), np.float32)
        pair = dict(state=z, delta=z, response=2 * z, student449=z, unguided=0.5 * z)

        def predict(state: np.ndarray, delta: np.ndarray) -> np.ndarray:
            return 2 * delta

        result, arrays = evaluate_case(
            pair, -3 * z, 2.0, [0, 0, 512, 256], predict, 0.0
        )
        np.testing.assert_array_equal(arrays["normal"], 2 * z)
        np.testing.assert_array_equal(arrays["zero_delta"], np.zeros_like(z))
        np.testing.assert_array_equal(arrays["shuffled_delta"], -2 * z)
        self.assertEqual(result["methods"]["normal"]["mse"], 0)
        self.assertEqual(result["methods"]["shuffled_delta"]["mse"], 16)
        self.assertTrue(result["replay"]["passed"])
        with self.assertRaisesRegex(ValueError, "replay"):
            evaluate_case(pair, -3 * z, 2.0, [0, 0, 512, 256], predict, 10.0)

    def test_input_payload_hash_checked_before_deserialization(self) -> None:
        from guidance_benchmark.pixart.response_diagnostic_run import Reader
        from guidance_benchmark.core.io import file_sha256

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root / "bad.npz"
            p.write_bytes(b"not an archive")
            reader = Reader(root, {"bad.npz": file_sha256(p)})
            p.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "integrity"):
                reader.payload("bad.npz", "npz")
            with self.assertRaises(ValueError):
                reader.read("../escape")

    def test_atomic_case_resume_rejects_corruption_and_config_changes(self) -> None:
        from guidance_benchmark.pixart.response_diagnostic_run import CaseStore

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = CaseStore(root, {"input_sha": "a"})
            # An uncommitted payload never becomes a completed case.
            (root / "0").mkdir()
            (root / "0/7.json").write_text("{}")
            self.assertIsNone(store.read("0/7"))
            store.write(
                "0/7",
                {"status": "complete", "value": 7},
                {"normal": np.ones((4, 2, 2))},
            )
            self.assertEqual(store.read("0/7")["value"], 7)
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                CaseStore(root, {"input_sha": "b"})
            (root / "0/7.npz").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "integrity"):
                store.read("0/7")

    def test_case_failure_isolated_and_restart_does_not_repeat_complete(self) -> None:
        from guidance_benchmark.pixart.response_diagnostic_run import (
            CaseStore,
            run_cases,
        )

        calls = []

        def compute(item: dict) -> tuple:
            calls.append(item["id"])
            if item["id"] == 7:
                raise ValueError("fixture invalid")
            return {"value": item["id"]}, {"normal": np.ones((4, 2, 2))}

        with tempfile.TemporaryDirectory() as tmp:
            store = CaseStore(Path(tmp), {"input_sha": "a"})
            items = [dict(key="0/7", id=7), dict(key="0/8", id=8)]
            records = run_cases(items, store, compute)
            self.assertEqual([r["status"] for r in records], ["failed", "complete"])
            self.assertEqual(records[1]["value"], 8)
            run_cases(items, store, compute)
            self.assertEqual(calls, [7, 8])

    def test_real_adapter_fixture_executes_and_resumes_without_source_mutation(
        self,
    ) -> None:
        import torch
        from guidance_benchmark.core.io import _atomic_npz, file_sha256
        from guidance_benchmark.pixart.response.model import ResponseNet
        from guidance_benchmark.pixart.response_diagnostic_run import (
            execute,
            load_predictor,
            Reader,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            source.mkdir()
            output = root / "output"
            row = dict(
                image_id=7,
                caption_id=70,
                prompt="A cat",
                category="cat",
                box_xyxy_512=[0, 0, 256, 256],
            )
            z = np.ones((4, 64, 64), np.float32)
            metadata = dict(
                row=row, phase="development", seed=29, initial_noise_sha256="a" * 64
            )
            _atomic_npz(
                source / "pair.npz",
                state=z,
                delta=z,
                response=2 * z,
                unguided=z,
                guided=3 * z,
                student449=z,
                _metadata=np.frombuffer(json.dumps(metadata).encode(), dtype=np.uint8),
            )
            _atomic_npz(source / "other.npz", delta=-3 * z)
            cfg = dict(unit="E14", epochs=30)
            torch.save(
                dict(epoch=30, config=cfg, model=ResponseNet().state_dict()),
                source / "adapter.pt",
            )
            saved = dict(
                mse=4.0, iou=0.2, center=False, noise_seed=29, noise_sha="a" * 64
            )
            item = dict(
                key="0/7",
                replicate=0,
                row=row,
                pair="pair.npz",
                other_pair="other.npz",
                saved=dict(tdm_learned=saved, tdm_scalar=dict(saved, iou=0.3)),
            )
            hashes = {p.name: file_sha256(p) for p in source.iterdir()}
            rep = dict(
                index=0,
                checkpoint="adapter.pt",
                config=cfg,
                alpha=2.0,
                seeds={"adapter_seed": 31},
                items=[item],
            )
            manifest = dict(source_hashes=hashes, replicates=[rep])
            report = execute(source, manifest, output, smoke=True)
            self.assertEqual(report["status"], "complete")
            self.assertEqual(report["completed"], 1)
            ptr = (output / "cases/0/7.commit.json").read_bytes()
            execute(source, manifest, output, smoke=True)
            self.assertEqual((output / "cases/0/7.commit.json").read_bytes(), ptr)
            self.assertEqual({p.name: file_sha256(p) for p in source.iterdir()}, hashes)
            with self.assertRaisesRegex(ValueError, "config"):
                load_predictor(Reader(source, hashes), dict(rep, config={"epochs": 29}))

    def test_undefined_direction_does_not_crash_all_replicate_summary(self) -> None:
        from guidance_benchmark.pixart.response_diagnostic import evaluate_case
        from guidance_benchmark.pixart.response_diagnostic_report import summarize

        zero = np.zeros((4, 2, 2), np.float32)
        pair = dict(
            state=zero, delta=zero, response=zero, student449=zero, unguided=zero
        )
        metrics, _ = evaluate_case(
            pair, zero, 0.0, [0, 0, 256, 256], lambda s, d: zero, 0.0
        )
        saved = dict(iou=0.0, center=False)
        records = [
            dict(
                metrics,
                status="complete",
                replicate=i,
                saved=dict(tdm_learned=saved, tdm_scalar=saved),
            )
            for i in range(3)
            for _ in range(64)
        ]
        summary = summarize(records, 192)
        self.assertEqual(summary["status"], "complete")
        self.assertEqual(
            summary["signals"]["direction_deficit_vs_scalar"], "unavailable/undefined"
        )

    def test_corrupt_resumed_case_is_reported_without_overwrite_or_blocking(
        self,
    ) -> None:
        from guidance_benchmark.pixart.response_diagnostic_run import (
            CaseStore,
            run_cases,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = CaseStore(root, {"input_sha": "a"})
            store.write("0/7", {"status": "complete"}, {"normal": np.ones((4, 2, 2))})
            broken = root / "0/7.npz"
            broken.write_bytes(b"corrupt original")

            def compute(item: dict) -> tuple:
                return {"value": 8}, {"normal": np.ones((4, 2, 2))}

            result = run_cases(
                [dict(key="0/7", id=7), dict(key="0/8", id=8)], store, compute
            )
            self.assertEqual([r["status"] for r in result], ["failed", "complete"])
            self.assertEqual(broken.read_bytes(), b"corrupt original")
            self.assertTrue((root / "0/7.resume-error.json").is_file())

    def test_report_correlates_paired_mse_gain_not_just_raw_mse(self) -> None:
        from guidance_benchmark.pixart.response_diagnostic import evaluate_case
        from guidance_benchmark.pixart.response_diagnostic_report import summarize

        z = np.ones((4, 2, 2), np.float32)
        records = []
        pair = dict(state=z, delta=z, response=2 * z, student449=z, unguided=z)
        for alpha, iou in ((1.0, 0.1), (0.0, 0.4)):
            metrics, _ = evaluate_case(
                pair, -z, alpha, [0, 0, 256, 256], lambda s, d: 2 * d, 0.0
            )
            saved = dict(tdm_learned={"iou": iou}, tdm_scalar={"iou": 0.0})
            records.append(dict(metrics, status="complete", replicate=0, saved=saved))
        summary = summarize(records, 2)
        self.assertAlmostEqual(
            summary["replicates"][0]["associations"]["mse_gain"], 1.0
        )
        self.assertIsNone(summary["replicates"][0]["associations"]["mse"])
