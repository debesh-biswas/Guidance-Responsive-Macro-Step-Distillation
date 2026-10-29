"""A8 detector-only mechanics on static synthetic fixtures, never real models."""

from __future__ import annotations
import importlib
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image


class ReassessmentTests(unittest.TestCase):
    def test_paired_summary_quality_and_two_metric_rule(self) -> None:
        m = importlib.import_module("guidance_benchmark.pixart.reassessment")
        quality = {
            name: dict(
                complete=True,
                mse=0.1 if name == "learned" else 0.2,
                clip_ratio=1.0,
                kid_excess=0.0,
            )
            for name in m.METHODS
        }
        inventory = dict(
            seeds=[29, 31, 37],
            rows_per_seed=2,
            original_methods=quality,
            calibration=dict(gain=0.1, kid_allowance=0.01),
            original_status="development_response_failed",
        )
        records = []
        for seed in inventory["seeds"]:
            for image in (1, 2):
                for method in m.METHODS:
                    good = method in ("learned", "oracle") or (
                        method == "scalar" and image == 1
                    )
                    records.append(
                        dict(
                            seed=seed,
                            image_id=image,
                            method=method,
                            status="completed",
                            placement_iou_030=good,
                            placement_center=good,
                            placement_iou_050=False,
                            max_target_iou=0.4 if good else 0.0,
                            original_csr=False,
                        )
                    )
        report = m.summarize(inventory, records)
        self.assertTrue(report["compatibility_proposal_eligible"])
        self.assertEqual(
            report["methods"]["learned"]["statistics"]["placement_iou_030"]["mean"], 1.0
        )
        self.assertEqual(
            report["paired_learned_minus_scalar"]["placement_center"]["statistics"][
                "mean"
            ],
            0.5,
        )
        self.assertEqual(report["original_status"], "development_response_failed")
        for record in records:
            if record["method"] == "learned":
                record["placement_center"] = False
        self.assertFalse(
            m.summarize(inventory, records)["compatibility_proposal_eligible"]
        )

    def test_failure_denominators_and_strict_disagreement_block_proposal(self) -> None:
        m = importlib.import_module("guidance_benchmark.pixart.reassessment")
        quality = {
            name: dict(
                complete=True,
                mse=0.1 if name == "learned" else 0.2,
                clip_ratio=1.0,
                kid_excess=0.0,
            )
            for name in m.METHODS
        }
        inventory = dict(
            seeds=[29],
            rows_per_seed=2,
            original_methods=quality,
            calibration=dict(gain=0.1, kid_allowance=0.01),
            original_status="development_response_failed",
        )
        records = [
            dict(
                seed=29,
                image_id=i,
                method=name,
                status="completed",
                placement_iou_030=True,
                placement_center=True,
                placement_iou_050=True,
                max_target_iou=0.8,
                original_csr=False,
            )
            for i in (1, 2)
            for name in m.METHODS
        ]
        records[0].update(
            status="failed",
            placement_iou_030=False,
            placement_center=False,
            placement_iou_050=False,
            max_target_iou=0.0,
        )
        report = m.summarize(inventory, records)
        self.assertEqual(
            report["methods"]["unguided"]["statistics"]["placement_iou_030"]["mean"],
            0.5,
        )
        self.assertFalse(report["compatibility_proposal_eligible"])
        self.assertGreater(report["strict_disagreements"], 0)

    def test_runner_reuses_intact_scores_and_rejects_tampering(self) -> None:
        m = importlib.import_module("guidance_benchmark.pixart.reassessment")
        from guidance_benchmark.pixart.annotations import digest

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            path = base / "fixture.png"
            Image.fromarray(np.zeros((4, 4, 3), np.uint8)).save(path)
            unit = dict(
                key="29/1/learned",
                seed=29,
                image_id=1,
                method="learned",
                path=str(path),
                image_sha256=digest(path),
                target=[0.0, 0.0, 4.0, 4.0],
                target_label=7,
                original_csr=True,
                original_valid=True,
            )
            inventory = dict(fingerprint="fixture", units=[unit], image_size=4)
            calls = []

            def detector(image: np.ndarray) -> dict:
                calls.append(1)
                return dict(boxes=[[0.0, 0.0, 4.0, 4.0]], scores=[0.9], labels=[7])

            records = m.run_units(inventory, base / "out", detector)
            self.assertEqual(len(calls), 1)
            self.assertTrue(records[0]["placement_iou_030"])
            m.run_units(
                inventory,
                base / "out",
                lambda image: (_ for _ in ()).throw(
                    AssertionError("duplicate inference")
                ),
            )
            bad = dict(inventory, fingerprint="different")
            with self.assertRaises(ValueError):
                m.run_units(bad, base / "out", detector)
            path.write_bytes(path.read_bytes() + b"changed")
            with self.assertRaises(ValueError):
                m.run_units(inventory, base / "out", detector)

    def test_only_detector_symbols_are_used_by_adapter(self) -> None:
        m = importlib.import_module("guidance_benchmark.pixart.reassessment")
        import inspect

        source = inspect.getsource(m.Detector)
        for forbidden in (
            "CLIPModel",
            "Inception",
            "PixArt",
            "T5Encoder",
            "Autoencoder",
        ):
            self.assertNotIn(forbidden, source)

    def test_prepare_resolves_committed_source_paths_without_double_prefix(
        self,
    ) -> None:
        from unittest.mock import patch
        from guidance_benchmark.pixart.annotations import digest

        m = importlib.import_module("guidance_benchmark.pixart.reassessment")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "original"
            root.mkdir()
            report = root / "report.json"
            report.write_text("{}")
            summary = Path(tmp) / "summary.json"
            import json

            summary.write_text(
                json.dumps(
                    dict(
                        source_sha256={
                            str(report.relative_to(Path(tmp))): digest(report)
                        }
                    )
                )
            )
            import os

            previous = Path.cwd()
            try:
                os.chdir(tmp)
                with patch.object(m, "ORIGINAL_SUMMARY", summary):
                    with self.assertRaises(FileNotFoundError) as caught:
                        m.prepare(root, Path(tmp) / "new")
                    self.assertEqual(
                        caught.exception.filename, str(root / "images/fingerprint.json")
                    )
            finally:
                os.chdir(previous)

    def test_detector_failures_are_zero_recorded_and_not_automatically_retried(
        self,
    ) -> None:
        from guidance_benchmark.pixart.annotations import digest

        m = importlib.import_module("guidance_benchmark.pixart.reassessment")
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            image = base / "fixture.png"
            Image.fromarray(np.zeros((4, 4, 3), np.uint8)).save(image)
            units = [
                dict(
                    key=f"29/{i}/learned",
                    seed=29,
                    image_id=i,
                    method="learned",
                    path=str(image),
                    image_sha256=digest(image),
                    target=[0.0, 0.0, 4.0, 4.0],
                    target_label=7,
                    original_csr=False,
                    original_valid=True,
                )
                for i in range(5)
            ]
            inv = dict(fingerprint="fixture", units=units, image_size=4)
            calls = []

            def broken(image: np.ndarray) -> dict:
                calls.append(1)
                raise RuntimeError("injected detector failure")

            with self.assertRaisesRegex(RuntimeError, "three consecutive"):
                m.run_units(inv, base / "out", broken)
            self.assertEqual(len(calls), 3)
            # The registered three-runtime-failure stop must survive restart.
            with self.assertRaisesRegex(RuntimeError, "three consecutive"):
                m.run_units(inv, base / "out", broken)
            self.assertEqual(len(calls), 3)
            (base / "out/scores/29/0/learned.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "integrity"):
                m.run_units(inv, base / "out", broken)

    def test_detector_adapter_preserves_preprocessing_threshold_and_actual_boxes(
        self,
    ) -> None:
        from types import SimpleNamespace
        from unittest.mock import patch
        import torch

        m = importlib.import_module("guidance_benchmark.pixart.reassessment")
        calls = []

        class Batch(dict):
            def to(self, device: str) -> Batch:
                calls.append(("batch_device", device))
                return self

        class Processor:
            @classmethod
            def from_pretrained(cls, folder: str, **kwargs: object) -> Processor:
                calls.append(("processor", folder, kwargs))
                return cls()

            def __call__(self, **kwargs: object) -> Batch:
                self.image = kwargs["images"]
                return Batch()

            def post_process_object_detection(
                self, output: object, **kwargs: object
            ) -> list[dict]:
                calls.append(("post", kwargs))
                return [
                    dict(
                        boxes=torch.tensor([[0.0, 0.0, 100.0, 40.0]]),
                        scores=torch.tensor([0.8]),
                        labels=torch.tensor([7]),
                    )
                ]

        class Model:
            @classmethod
            def from_pretrained(cls, folder: str, **kwargs: object) -> Model:
                calls.append(("model", folder, kwargs))
                return cls()

            def float(self) -> Model:
                return self

            def to(self, device: str) -> Model:
                return self

            def eval(self) -> Model:
                return self

            def requires_grad_(self, flag: bool) -> Model:
                self.flag = flag
                return self

            def __call__(self, **kwargs: object) -> object:
                if torch.is_grad_enabled():
                    raise AssertionError("grad enabled")
                return object()

        shim = SimpleNamespace(
            AutoImageProcessor=Processor, RTDetrForObjectDetection=Model
        )
        actual_tensor = torch.tensor
        with (
            patch.dict("sys.modules", transformers=shim),
            patch.object(
                torch, "tensor", side_effect=lambda x, **kwargs: actual_tensor(x)
            ),
        ):
            detector = m.Detector(dict(detector="frozen-local-folder"))
            result = detector(np.zeros((512, 512, 3), np.uint8))
        self.assertEqual(result["boxes"], [[0.0, 0.0, 100.0, 40.0]])
        self.assertEqual(result["labels"], [7])
        self.assertFalse(detector.model.flag)
        self.assertEqual(
            calls[0],
            (
                "processor",
                "frozen-local-folder",
                dict(local_files_only=True, use_fast=False),
            ),
        )
        self.assertEqual(
            calls[1], ("model", "frozen-local-folder", dict(local_files_only=True))
        )
        post = next(c for c in calls if c[0] == "post")[1]
        self.assertEqual(
            post["threshold"],
            float(np.nextafter(np.float32(0.30), np.float32(-np.inf))),
        )
        self.assertEqual(post["target_sizes"].tolist(), [[512, 512]])

    def test_original_fingerprint_is_authenticated_against_committed_records(
        self,
    ) -> None:
        from unittest.mock import patch
        import hashlib
        import json

        m = importlib.import_module("guidance_benchmark.pixart.reassessment")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "manifest.json"
            manifest.write_text('{"output_sha256":{"development":"abc"}}')
            assets = root / "assets.json"
            assets.write_text(
                json.dumps(
                    dict(
                        pins=dict(detector="pin"),
                        model_sha256=dict(detector={"weights": "hash"}),
                        versions={"torch": "version"},
                    )
                )
            )
            fp = dict(
                manifest=json.loads(manifest.read_text()),
                assets=json.loads(assets.read_text()),
                sources={
                    "src/fixture.py": hashlib.sha256(b"frozen source").hexdigest()
                },
            )
            run = dict(attempts=[dict(git_commit="frozen", git_dirty=False)])
            with (
                patch.object(m, "FROZEN_MANIFEST", manifest),
                patch.object(m, "FROZEN_ASSETS", assets),
                patch.object(
                    m.subprocess, "check_output", return_value=b"frozen source"
                ),
            ):
                m.authenticate_original(fp, run)
                fp["assets"]["model_sha256"]["detector"]["weights"] = "changed"
                with self.assertRaisesRegex(ValueError, "detector"):
                    m.authenticate_original(fp, run)

    def test_terminal_metadata_is_saved_when_detector_initialization_fails(
        self,
    ) -> None:
        from unittest.mock import patch

        m = importlib.import_module("guidance_benchmark.pixart.reassessment")
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(m, "validate_inventory"),
        ):

            def unavailable(inventory: dict) -> object:
                raise RuntimeError("injected constructor failure")

            out = Path(tmp)
            with self.assertRaisesRegex(RuntimeError, "constructor failure"):
                m.execute({}, out, dict(job_id="fixture", start="fixed"), unavailable)
            run = m.read(out / "run-fixture.json")
            self.assertEqual(run["status"], "failed")
            self.assertIn("end", run)
            self.assertGreaterEqual(run["runtime_seconds"], 0.0)
            self.assertEqual(run["error"]["type"], "RuntimeError")

    def test_saved_only_execution_end_to_end_reports_and_reuses_predictions(
        self,
    ) -> None:
        from guidance_benchmark.pixart.annotations import digest

        m = importlib.import_module("guidance_benchmark.pixart.reassessment")
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            image = base / "fixture.png"
            Image.fromarray(np.zeros((4, 4, 3), np.uint8)).save(image)
            units = [
                dict(
                    key=f"{seed}/{i}/{method}",
                    seed=seed,
                    image_id=i,
                    method=method,
                    path=str(image),
                    image_sha256=digest(image),
                    target=[0.0, 0.0, 4.0, 4.0],
                    target_label=7,
                    original_csr=True,
                    original_valid=True,
                )
                for seed in (29, 31, 37)
                for i in (1, 2)
                for method in m.METHODS
            ]
            quality = {
                name: dict(
                    complete=True,
                    mse=0.1 if name == "learned" else 0.2,
                    clip_ratio=1.0,
                    kid_excess=0.0,
                )
                for name in m.METHODS
            }
            inv = dict(
                units=units,
                seeds=[29, 31, 37],
                rows_per_seed=2,
                image_size=4,
                code=m.source_hashes(),
                sources={str(image): digest(image)},
                model_files={},
                original_methods=quality,
                calibration=dict(gain=0.1, kid_allowance=0.01),
                original_status="development_response_failed",
            )
            inv["fingerprint"] = m.fingerprint(inv)
            out = base / "out"
            m._atomic_json(inv, out / "inventory.json")
            calls = []

            def detector(image: np.ndarray) -> dict:
                calls.append(1)
                return dict(boxes=[[0.0, 0.0, 4.0, 4.0]], scores=[0.9], labels=[7])

            m.execute(inv, out, dict(job_id="fixture1"), lambda value: detector)
            self.assertEqual(len(calls), 24)
            self.assertEqual(m.read(out / "report.json")["status"], "completed")
            self.assertFalse(
                m.read(out / "report.json")["compatibility_proposal_eligible"]
            )
            self.assertEqual(
                m.read(out / "manifest.json")["report_sha256"],
                digest(out / "report.json"),
            )
            self.assertIn(
                "no student compatibility test", (out / "report.md").read_text()
            )
            m.execute(inv, out, dict(job_id="fixture2"), lambda value: detector)
            self.assertEqual(len(calls), 24)
            self.assertEqual(m.read(out / "run-fixture2.json")["status"], "completed")
