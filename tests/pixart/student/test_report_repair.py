"""Saved-report roundtrip precision and bounded checkpoint metadata reads."""

from __future__ import annotations
import copy
import importlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
from guidance_benchmark.pixart.student import evaluate
from guidance_benchmark.pixart.student.runtime import StudentCheckpoint


class ReportRepairTests(unittest.TestCase):
    def test_roundoff_acceptance_keeps_structure_counts_and_nonfinite_strict(
        self,
    ) -> None:
        module = importlib.import_module("guidance_benchmark.pixart.student.reporting")
        expected = dict(
            count=64,
            complete=True,
            metric=0.003,
            missing=None,
            rows=[dict(seed=29, value=1.0)],
        )
        tiny = copy.deepcopy(expected)
        tiny["metric"] += 4.44e-16
        audit = module.assert_report_equivalent(expected, tiny)
        self.assertEqual(len(audit), 1)
        self.assertEqual(audit[0]["path"], "/metric")
        for key, value in [
            ("count", 65),
            ("count", 64.0),
            ("complete", 1),
            ("metric", 0.004),
            ("metric", float("nan")),
            ("metric", float("inf")),
            ("missing", 0.0),
        ]:
            changed = copy.deepcopy(expected)
            changed[key] = value
            with self.assertRaises(ValueError):
                module.assert_report_equivalent(expected, changed)
        changed = copy.deepcopy(expected)
        changed["extra"] = 0
        with self.assertRaises(ValueError):
            module.assert_report_equivalent(expected, changed)
        changed = copy.deepcopy(expected)
        changed["rows"] = []
        with self.assertRaises(ValueError):
            module.assert_report_equivalent(expected, changed)

    def test_teacher_validates_roundoff_and_returns_original_canonical_values(
        self,
    ) -> None:
        original = dict(
            status="completed", methods=dict(original=dict(csr=0.25, kid=0.003))
        )
        recalculated = copy.deepcopy(original)
        recalculated["methods"]["original"]["kid"] += 4.44e-16

        class Store:
            def frozen(self, name: str) -> dict:
                return copy.deepcopy(original)

        with (
            patch.object(evaluate, "validate_store", return_value=Store()),
            patch.object(evaluate, "report_units", return_value=recalculated),
        ):
            result = evaluate.validated_teacher(
                Path("/unused"), dict(fingerprint={}), []
            )
        self.assertEqual(result, original)
        changed = copy.deepcopy(recalculated)
        changed["methods"]["original"]["csr"] = 0.5
        with (
            patch.object(evaluate, "validate_store", return_value=Store()),
            patch.object(evaluate, "report_units", return_value=changed),
        ):
            with self.assertRaises(ValueError):
                evaluate.validated_teacher(Path("/unused"), dict(fingerprint={}), [])

    def test_mmap_checkpoint_keeps_hash_fingerprint_and_path_checks(self) -> None:
        fingerprint = dict(iterations=2, checkpoint_interval=1, seed=29)
        state = dict(
            step=2,
            models={n: dict(weight=torch.ones(2)) for n in ("unet", "unet_fake")},
            optimizers={n: {} for n in ("optimizer", "optimizer_d")},
            scheduler={},
            scaler=None,
            rng=dict(torch=torch.zeros(1), cuda=[], numpy={}, python={}),
            timings=[0.1, 0.1],
            optimizer_step_skipped=[{}, {}],
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = StudentCheckpoint(root, fingerprint)
            checkpoint.save(state)
            with patch.object(torch, "load", wraps=torch.load) as load:
                found = checkpoint.latest(metadata_only=True)
            self.assertTrue(load.call_args.kwargs["mmap"])
            self.assertEqual(found["step"], 2)
            with self.assertRaises(ValueError):
                StudentCheckpoint(root, dict(fingerprint, seed=31)).latest(
                    metadata_only=True
                )
            pointer = json.loads((root / "latest.json").read_text())
            file = root / pointer["file"]
            file.write_bytes(file.read_bytes() + b"corrupt")
            with patch.object(
                torch, "load", side_effect=AssertionError("must fail before load")
            ):
                with self.assertRaises(ValueError):
                    checkpoint.latest(metadata_only=True)
            pointer["file"] = "../escape.pt"
            (root / "latest.json").write_text(json.dumps(pointer))
            with self.assertRaises(ValueError):
                checkpoint.latest(metadata_only=True)

    def test_saved_only_renderer_has_all_seeds_gates_and_metric_scope(self) -> None:
        module = importlib.import_module(
            "guidance_benchmark.pixart.student.saved_report"
        )
        stats = {
            key: dict(mean=0.5, std=0.1)
            for key in (
                "csr",
                "placement_iou_030",
                "placement_center",
                "mean_max_target_iou",
                "clip",
                "clip_ratio",
                "kid_excess",
                "fid_teacher_reference",
                "kid_teacher_reference",
                "generation_seconds_mean",
            )
        }
        methods = {
            arm: dict(
                complete=True,
                eligible_baseline=True,
                pooled_clip_ratio=0.99,
                statistics=stats,
                per_seed=[
                    dict(model_seed=s, seed=g, status="validated", complete=True)
                    for s, g in zip((9601, 9613, 9623), (9203, 9209, 9221))
                ],
            )
            for arm in ("tdm", "gad")
        }
        teacher = dict(
            methods={
                name: dict(statistics=stats)
                for name in ("original", "spatial", "original_guided", "spatial_guided")
            }
        )
        provenance = dict(
            original_execution_commit="abc",
            repair_commit="def",
            actual_allocated_gpu_hours=134.441111,
            checkpoint_audit=[
                dict(
                    seed=s,
                    arm=a,
                    attempted_iterations=2000,
                    student_applied_updates=1997,
                    fake_applied_updates=2000,
                    gpu="fixture",
                )
                for s in (9601, 9613, 9623)
                for a in ("tdm", "gad")
            ],
        )
        text = module.render_markdown(
            dict(status="completed", methods=methods),
            teacher,
            provenance,
            dict(kid_allowance=0.0068),
        )
        for value in (
            "9601",
            "9613",
            "9623",
            "0.950000",
            "0.006800",
            "teacher-relative",
            "not canonical",
            "TDM",
            "GAD",
            "134.441",
            "No statistical superiority",
            "E11",
        ):
            self.assertIn(value, text)

    def test_saved_report_output_cannot_overwrite_input_stores(self) -> None:
        module = importlib.import_module(
            "guidance_benchmark.pixart.student.saved_report"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for output in (
                root,
                root / "teacher",
                root / "student-images" / "evil",
                root / "training" / "evil",
            ):
                with self.assertRaises(ValueError):
                    module.validate_output_directory(root, output)
            module.validate_output_directory(root, root / "report-repaired")

    def test_saved_only_build_preserves_original_and_binds_outputs(self) -> None:
        module = importlib.import_module(
            "guidance_benchmark.pixart.student.saved_report"
        )
        from guidance_benchmark.pixart.annotations import digest

        stats = {
            key: dict(mean=0.5, std=0.1)
            for key in (
                "csr",
                "placement_iou_030",
                "placement_center",
                "mean_max_target_iou",
                "clip",
                "clip_ratio",
                "kid_excess",
                "fid_teacher_reference",
                "kid_teacher_reference",
                "generation_seconds_mean",
            )
        }
        methods = {
            arm: dict(
                complete=True,
                eligible_baseline=True,
                pooled_clip_ratio=0.99,
                statistics=stats,
                per_seed=[
                    dict(model_seed=s, status="validated", complete=True)
                    for s in (9601, 9613, 9623)
                ],
            )
            for arm in ("tdm", "gad")
        }
        cfg = dict(seeds=[9601, 9613, 9623], arms=["tdm", "gad"], input_sha256={})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            unit = root / "registration"
            unit.mkdir()
            (unit / "queue.json").write_text(
                json.dumps(dict(actual_allocated_gpu_hours=134.441))
            )
            (root / "prepared.json").write_text(
                json.dumps(dict(fingerprint=dict(config=cfg, sources={})))
            )
            original = b'{"status":"incomplete","error":"old report"}\n'
            (root / "report.json").write_bytes(original)
            (root / "teacher").mkdir()
            (root / "teacher/report.json").write_text(
                json.dumps(
                    dict(
                        methods={
                            name: dict(statistics=stats)
                            for name in (
                                "original",
                                "spatial",
                                "original_guided",
                                "spatial_guided",
                            )
                        }
                    )
                )
            )
            for seed in cfg["seeds"]:
                for arm in cfg["arms"]:
                    folder = root / "training" / str(seed) / arm
                    folder.mkdir(parents=True)
                    (folder / "outcome.json").write_text(
                        json.dumps(
                            dict(
                                attempted_iterations=2000,
                                student_applied_updates=1997,
                                fake_applied_updates=2000,
                                gpu="fixture",
                            )
                        )
                    )
                    (folder / "latest.json").write_text(
                        json.dumps(dict(file="fixture.pt", sha256="fixture-only"))
                    )

            def aggregate(*args: object, **kwargs: object) -> dict:
                self.assertTrue(kwargs["metadata_only"])
                self.assertNotEqual(kwargs["output_path"], root / "report.json")
                result = dict(status="completed", methods=methods)
                kwargs["output_path"].write_text(json.dumps(result))
                return result

            with (
                patch.object(module, "config", return_value=cfg),
                patch.object(module, "UNIT", unit),
                patch.object(module, "verify_execution", return_value="abc"),
                patch.object(
                    module, "calibration", return_value=dict(kid_allowance=0.0068)
                ),
                patch.object(module.evaluate, "aggregate", side_effect=aggregate),
                patch.object(
                    module.evaluate,
                    "FreshStudent",
                    side_effect=AssertionError("no model"),
                ),
                patch.object(
                    module.evaluate,
                    "PlacementEvaluator",
                    side_effect=AssertionError("no evaluator"),
                ),
            ):
                output = root / "report-repaired"
                manifest = module.build_report(root, output, root / "unused-execution")
            self.assertEqual((root / "report.json").read_bytes(), original)
            self.assertEqual(
                (output / "original-incomplete-aggregate.json").read_bytes(), original
            )
            self.assertEqual(manifest["model_calls"], 0)
            self.assertEqual(
                manifest["allocation_registry_sha256"], digest(unit / "queue.json")
            )
            self.assertEqual(
                (output / "teacher-report.json").read_bytes(),
                (root / "teacher/report.json").read_bytes(),
            )
            self.assertEqual(len(manifest["checkpoint_audit"]), 6)
            for name, sha in manifest["output_sha256"].items():
                self.assertEqual(digest(output / name), sha)
            self.assertTrue((output / "report.md").is_file())

    def test_output_guard_rejects_symlinked_store_and_existing_output(self) -> None:
        module = importlib.import_module(
            "guidance_benchmark.pixart.student.saved_report"
        )
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "run"
            root.mkdir()
            shared = base / "shared-teacher"
            shared.mkdir()
            (root / "teacher").symlink_to(shared, target_is_directory=True)
            with self.assertRaises(ValueError):
                module.validate_output_directory(root, root / "teacher")
            output = root / "report-repaired"
            output.mkdir()
            (output / "report.md").symlink_to(shared / "report.md")
            with self.assertRaises(ValueError):
                module.validate_output_directory(root, output)

    def test_negative_and_mixed_gates_do_not_claim_two_eligible_baselines(self) -> None:
        module = importlib.import_module(
            "guidance_benchmark.pixart.student.saved_report"
        )
        report, teacher, provenance = self.renderer_fixture()
        for tdm, gad in ((False, False), (True, False)):
            report["methods"]["tdm"]["eligible_baseline"] = tdm
            report["methods"]["gad"]["eligible_baseline"] = gad
            text = module.render_markdown(
                report, teacher, provenance, dict(kid_allowance=0.0068)
            )
            self.assertNotIn("establish eligible fresh TDM/GAD baselines", text)
            self.assertIn("not all", text)

    def test_teacher_report_links_paired_contrasts_and_both_clip_views(self) -> None:
        module = importlib.import_module(
            "guidance_benchmark.pixart.student.saved_report"
        )
        report, teacher, provenance = self.renderer_fixture()
        teacher["paired_csr_differences"] = {
            "spatial_minus_original": dict(statistics=dict(mean=0.1, std=0.01))
        }
        text = module.render_markdown(
            report, teacher, provenance, dict(kid_allowance=0.0068)
        )
        for phrase in (
            "teacher-report.json",
            "spatial_minus_original",
            "Conditioning-caption CLIP",
            "Paired",
        ):
            self.assertIn(phrase, text)

    @staticmethod
    def renderer_fixture() -> tuple[dict, dict, dict]:
        stats = {
            key: dict(mean=0.5, std=0.1)
            for key in (
                "csr",
                "placement_iou_030",
                "placement_center",
                "mean_max_target_iou",
                "clip",
                "conditioning_clip",
                "clip_ratio",
                "kid_excess",
                "fid_teacher_reference",
                "kid_teacher_reference",
                "generation_seconds_mean",
            )
        }
        report = dict(
            status="completed",
            methods={
                arm: dict(
                    complete=True,
                    eligible_baseline=True,
                    pooled_clip_ratio=0.99,
                    statistics=stats,
                    per_seed=[],
                )
                for arm in ("tdm", "gad")
            },
        )
        teacher = dict(
            methods={
                name: dict(statistics=stats)
                for name in ("original", "spatial", "original_guided", "spatial_guided")
            }
        )
        provenance = dict(
            original_execution_commit="abc",
            repair_commit="def",
            actual_allocated_gpu_hours=134.441,
            checkpoint_audit=[],
        )
        return report, teacher, provenance

    def test_execution_provenance_accepts_only_in_checkout_absolute_paths(self) -> None:
        module = importlib.import_module(
            "guidance_benchmark.pixart.student.saved_report"
        )
        from guidance_benchmark.pixart.annotations import digest

        with tempfile.TemporaryDirectory() as tmp:
            execution = Path(tmp) / "execution"
            relative = Path("src/guidance_benchmark/pixart/student/evaluate.py")
            source = execution / relative
            source.parent.mkdir(parents=True)
            source.write_text("original fixture source")
            with patch.object(
                module.subprocess, "check_output", return_value="original-commit\n"
            ):
                self.assertEqual(
                    module.verify_execution(execution, {str(source): digest(source)}),
                    "original-commit",
                )
                outside = Path(tmp) / "outside.py"
                outside.write_text("untrusted")
                with self.assertRaises(ValueError):
                    module.verify_execution(execution, {str(outside): digest(outside)})
                with self.assertRaises(ValueError):
                    module.verify_execution(
                        execution, {"../outside.py": digest(outside)}
                    )
