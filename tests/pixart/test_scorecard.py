"""Tiny saved-feature/geometry scorecard fixtures; never instantiate models."""

from __future__ import annotations
import importlib
import unittest
import numpy as np


class ScorecardTests(unittest.TestCase):
    def test_all_iou_cutoffs_include_boundaries_and_failures(self) -> None:
        m = importlib.import_module("guidance_benchmark.pixart.scorecard")
        rows = [
            dict(valid=True, max_iou=x, center=True)
            for x in (0.50, 0.30, 0.20, 0.15, 0.149)
        ]
        rows.append(dict(valid=False, max_iou=1.0, center=True))
        result = m.placement(rows, 6)
        for name, success in (
            ("iou_050", 1),
            ("iou_030", 2),
            ("iou_020", 3),
            ("iou_015", 4),
        ):
            self.assertEqual(result[name]["successes"], success)
            self.assertEqual(result[name]["rate"], success / 6)
        self.assertEqual(result["center"]["successes"], 5)
        self.assertEqual(result["requested"], 6)

    def test_fid_and_unbiased_kid_use_same_saved_reference(self) -> None:
        m = importlib.import_module("guidance_benchmark.pixart.scorecard")
        reference = np.array([[-1.0, 0.0], [1.0, 0.0]])
        quality = m.distribution(reference + [2.0, 0.0], reference, reference, 2)
        self.assertTrue(quality["available"])
        self.assertAlmostEqual(quality["fid"], 4.0)
        self.assertAlmostEqual(quality["kid"], 6.25)
        self.assertAlmostEqual(quality["kid_excess"], 9.5)
        self.assertAlmostEqual(
            m.distribution(reference, reference, reference, 2)["kid"], -3.25
        )

    def test_missing_feature_seed_is_not_silently_averaged_away(self) -> None:
        m = importlib.import_module("guidance_benchmark.pixart.scorecard")
        reference = np.array([[-1.0, 0.0], [1.0, 0.0]])
        groups = []
        for seed in (29, 31, 37):
            rows = [dict(valid=True, max_iou=0.4, center=True)] * 2
            quality = m.distribution(
                None if seed == 31 else reference, reference, reference, 2
            )
            groups.append(
                dict(seed=seed, placement=m.placement(rows, 2), quality=quality)
            )
        result = m.aggregate(groups)
        self.assertEqual(result["requested"], 6)
        self.assertIsNone(result["statistics"]["fid"])
        self.assertFalse(result["all_quality_available"])
        self.assertEqual(result["statistics"]["iou_030"]["mean"], 1.0)

    def test_saved_detection_geometry_must_match_frozen_labels(self) -> None:
        m = importlib.import_module("guidance_benchmark.pixart.scorecard")
        saved = dict(
            csr=False, placement_iou_030=True, placement_center=True, max_target_iou=0.4
        )
        row = m.geometry(
            [[0.0, 0.0, 100.0, 40.0]], [0.30], [7], 7, [0.0, 0.0, 100.0, 100.0], saved
        )
        self.assertAlmostEqual(row["max_iou"], 0.4)
        with self.assertRaisesRegex(ValueError, "concordance"):
            m.geometry(
                [[0.0, 0.0, 100.0, 40.0]],
                [0.30],
                [7],
                7,
                [0.0, 0.0, 100.0, 100.0],
                dict(saved, csr=True),
            )

    def test_generated_report_contains_both_distances_and_every_cutoff(self) -> None:
        import tempfile
        from pathlib import Path

        m = importlib.import_module("guidance_benchmark.pixart.scorecard")
        reference = np.array([[-1.0, 0.0], [1.0, 0.0]])
        groups = [
            dict(
                seed=seed,
                placement=m.placement(
                    [dict(valid=True, max_iou=0.4, center=True)] * 2, 2
                ),
                quality=m.distribution(reference, reference, reference, 2),
            )
            for seed in (29, 31, 37)
        ]
        report = dict(
            limitation="Teacher-reference only",
            reference="fixed saved reference",
            methods={"fixture": dict(label="Fixture", **m.aggregate(groups))},
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.md"
            m.write_report(report, path)
            body = path.read_text()
            for label in (
                "IoU≥0.50",
                "IoU≥0.30",
                "IoU≥0.20",
                "IoU≥0.15",
                "Teacher-FID",
                "Teacher-KID",
            ):
                self.assertIn(label, body)

    def test_saved_feature_commit_chain_and_end_check_detect_tampering(self) -> None:
        import tempfile
        from pathlib import Path
        from guidance_benchmark.pixart.layout.storage import Store
        from guidance_benchmark.pixart.annotations import digest

        m = importlib.import_module("guidance_benchmark.pixart.scorecard")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = Store(root / "store", dict(fixture=True))
            key = "29/1/original"
            store.generated(key, np.zeros((4, 4, 3), np.uint8), dict(valid=True))
            store.scored(key, dict(valid=True), np.zeros(2048, np.float32))
            anchors = {
                str(
                    store.path(key, "." + stage + ".commit.json").relative_to(root)
                ): digest(store.path(key, "." + stage + ".commit.json"))
                for stage in ("generated", "scored")
            }
            inputs = m.Inputs()
            _, _, feature = inputs.unit(store, key, anchors, root)
            self.assertEqual(feature.shape, (2048,))
            inputs.verify()
            path = store.path(key, ".features.npz")
            path.write_bytes(path.read_bytes() + b"changed")
            with self.assertRaises(ValueError):
                inputs.verify()

    def test_group_resume_reuses_metrics_and_rejects_cross_method_swap(self) -> None:
        import tempfile
        import shutil
        from pathlib import Path
        from unittest.mock import patch

        m = importlib.import_module("guidance_benchmark.pixart.scorecard")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sentinel = root / "source.json"
            sentinel.write_text("{}")
            inputs = m.Inputs()
            inputs.checked(sentinel)
            feature = np.zeros((64, 2048), np.float32)
            labels = dict(e11_unguided="Fixture unguided", e11_scalar="Fixture scalar")
            groups = {
                name: {
                    seed: dict(
                        records=[
                            dict(
                                valid=True,
                                max_iou=0.1 if name == "e11_unguided" else 0.4,
                                center=True,
                            )
                        ]
                        * 64,
                        features=feature,
                    )
                    for seed in m.SEEDS
                }
                for name in labels
            }
            data = dict(
                groups=groups,
                references={seed: feature for seed in m.SEEDS},
                baseline={seed: feature for seed in m.SEEDS},
            )
            ctx = dict(
                inputs=inputs,
                extractor=dict(fixture=True),
                e11_report=dict(
                    status="development_response_failed",
                    methods=dict(unguided={}, scalar={}),
                ),
                e12_reports={"report.json": dict(status="completed")},
            )
            out = root / "out"
            with (
                patch.object(m, "LABELS", labels),
                patch.object(m, "collect", return_value=data),
            ):
                partial = m.run(dict(ctx, compatible=False), root / "partial")
                self.assertEqual(partial["status"], "partial")
                self.assertEqual(partial["methods"]["e11_scalar"]["requested"], 192)
                self.assertIsNone(partial["methods"]["e11_scalar"]["statistics"]["fid"])
                first = m.run(ctx, out)
                with patch.object(
                    m,
                    "distribution",
                    side_effect=AssertionError("must reuse cached groups"),
                ):
                    self.assertEqual(m.run(ctx, out), first)
                for suffix in (".json", ".commit.json"):
                    shutil.copyfile(
                        out / "groups" / ("e11_unguided-9203" + suffix),
                        out / "groups" / ("e11_scalar-9203" + suffix),
                    )
                with self.assertRaises(ValueError):
                    m.run(ctx, out)

    def test_metadata_failure_gets_terminal_run_record(self) -> None:
        import tempfile
        import json
        from pathlib import Path
        from unittest.mock import patch

        m = importlib.import_module("guidance_benchmark.pixart.scorecard")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)

            def git(args: list[str], **kwargs: object) -> str:
                return "fixture\n" if "rev-parse" in args else ""

            with (
                patch(
                    "sys.argv",
                    [
                        "scorecard",
                        "run",
                        "--expected-commit",
                        "fixture",
                        "--output",
                        str(out),
                    ],
                ),
                patch.dict(
                    m.os.environ,
                    {"JOB_ID": "fixture", "VERIFY_PROJECT": "fixture", "NSLOTS": "2"},
                ),
                patch.object(m.subprocess, "check_output", side_effect=git),
                patch.object(m.os, "sched_getaffinity", return_value={0}),
                patch.object(
                    m,
                    "runtime_environment",
                    return_value=dict(torch_threads=1, torch_interop_threads=1),
                ),
                patch.object(
                    m, "context", side_effect=RuntimeError("injected metadata failure")
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "injected metadata"):
                    m.main()
            saved = json.loads((out / "run.json").read_text())
            self.assertEqual(saved["status"], "failed")
            self.assertIn("end", saved)

    def test_output_cannot_overwrite_or_nest_inside_original_inputs(self) -> None:
        import tempfile
        from pathlib import Path

        m = importlib.import_module("guidance_benchmark.pixart.scorecard")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = root / "original"
            for output in (original, original / "new", root):
                with self.assertRaises(ValueError):
                    m.validate_output(output, [original])
            m.validate_output(root / "separate", [original])

    def test_authenticated_nonfinite_features_preserve_placement_inputs(self) -> None:
        import tempfile
        from pathlib import Path
        from guidance_benchmark.pixart.layout.storage import Store
        from guidance_benchmark.pixart.annotations import digest

        m = importlib.import_module("guidance_benchmark.pixart.scorecard")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = Store(root / "store", dict(fixture=True))
            key = "29/1/original"
            store.generated(key, np.zeros((4, 4, 3), np.uint8), dict(valid=True))
            store.scored(key, dict(valid=True, csr=False), np.zeros(2048))
            import json

            feature_path = store.path(key, ".features.npz")
            np.savez(feature_path, feature=np.full(2048, np.nan))
            pointer = store.path(key, ".scored.commit.json")
            values = json.loads(pointer.read_text())
            values[".features.npz"] = digest(feature_path)
            pointer.write_text(json.dumps(values))
            anchors = {
                str(
                    store.path(key, "." + stage + ".commit.json").relative_to(root)
                ): digest(store.path(key, "." + stage + ".commit.json"))
                for stage in ("generated", "scored")
            }
            inputs = m.Inputs()
            gen, score, feature = inputs.unit(store, key, anchors, root)
            self.assertTrue(gen["valid"])
            self.assertFalse(score["csr"])
            self.assertIsNone(feature)
            self.assertTrue(inputs.feature_errors)
            inputs.verify()

    def test_runtime_is_bound_to_resume_identity(self) -> None:
        m = importlib.import_module("guidance_benchmark.pixart.scorecard")
        runtime = m.runtime_environment()
        self.assertIn("numpy", runtime["versions"])
        self.assertIn("torch", runtime["versions"])
        self.assertNotEqual(
            m.fingerprint(runtime), m.fingerprint(dict(runtime, python="other"))
        )
