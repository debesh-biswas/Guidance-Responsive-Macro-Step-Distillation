import unittest

import numpy as np

from guidance_benchmark.legacy.mnist.mnist_saved_diagnosis import (
    by_class,
    component_flags,
)


class SavedDiagnosisTests(unittest.TestCase):
    def test_disjoint_components_and_empty_class(self):
        arrays = {
            "raw_images": np.zeros((5, 32, 32)),
            "confidence": np.array([0.9, 0.1, 0.9, 0.1, 0.9]),
            "in_pixel_manifold": np.array([1, 1, 0, 0, 1], dtype=bool),
            "evaluator_class": np.zeros(5, dtype=int),
            "targets": np.zeros(5, dtype=int),
            "quality_proxy": np.array([1, 0, 0, 0, 0], dtype=bool),
            "success_proxy": np.array([1, 0, 0, 0, 0], dtype=bool),
            "sample_ids": np.arange(5),
        }
        arrays["raw_images"][4, 0, 0] = np.nan
        flags = component_flags(arrays, 0.5)
        counts = [
            int(flags[name].sum())
            for name in (
                "quality",
                "confidence_only_reject",
                "membership_only_reject",
                "both_reject",
                "nonfinite",
            )
        ]
        self.assertEqual(counts, [1] * 5)
        rows = by_class(arrays["evaluator_class"], flags["quality"])
        self.assertEqual(rows[0]["quality_rate"], 0.2)
        self.assertIsNone(rows[1]["quality_rate"])
        arrays["quality_proxy"][1] = True
        with self.assertRaisesRegex(ValueError, "flags disagree"):
            component_flags(arrays, 0.5)

    def test_shape_and_class_validation(self):
        with self.assertRaisesRegex(ValueError, "shape/count"):
            component_flags({"raw_images": np.zeros((0, 32, 32))}, 0.5)

    def test_static_complete_saved_input_and_corruption(self):
        import json
        import tempfile
        from pathlib import Path
        from guidance_benchmark.legacy.mnist.mnist_saved_diagnosis import (
            digest,
            inspect,
        )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "units").mkdir()
            provenance = {
                "confidence_threshold": 0.5,
                "classifier_sha256": {"frozen": "hash"},
            }
            report = {"provenance": provenance, "development": {}, "training": {}}
            state = {"provenance": provenance, "completed": {}}
            for family in ("flow", "diffusion"):
                report["development"][family] = {}
                report["training"][family] = {"snapshots": {}}
                for epoch in (20, 50, 100):
                    metrics = {
                        "quality_proxy_rate": 1.0,
                        "pixel_precision_proxy": 1.0,
                        "pixel_recall_proxy": 0.9,
                        "class_fractions": [0.1] * 10,
                    }
                    report["training"][family]["snapshots"][str(epoch)] = {
                        "sha256": "teacher"
                    }
                    report["development"][family][str(epoch)] = {
                        "unguided": {
                            "seeds": [131, 137, 139],
                            "per_seed": [metrics] * 3,
                        }
                    }
                    for seed in (131, 137, 139):
                        key = f"development-{family}-e{epoch}-unguided-{seed}"
                        path = root / "units" / (key + ".npz")
                        targets = np.arange(10)
                        np.random.default_rng(1201).shuffle(targets)
                        np.savez(
                            path,
                            raw_images=np.zeros((10, 32, 32)),
                            confidence=np.ones(10),
                            evaluator_class=np.arange(10),
                            targets=targets,
                            in_pixel_manifold=np.ones(10, bool),
                            quality_proxy=np.ones(10, bool),
                            success_proxy=np.arange(10) == targets,
                            sample_ids=np.array(
                                [f"e7-development-{i:06d}" for i in range(10)]
                            ),
                        )
                        config = {
                            "phase": "development",
                            "family": family,
                            "epoch": epoch,
                            "tau": None,
                            "strength": 0.0,
                            "seed": seed,
                            "target_seed": 1201,
                            "threshold": 0.5,
                            "classifier_sha256": provenance["classifier_sha256"],
                            "teacher_sha256": "teacher",
                            "count": 10,
                        }
                        record = path.with_suffix(".json")
                        record.write_text(
                            json.dumps(
                                {
                                    "config": config,
                                    "artifact_sha256": digest(path),
                                    "metrics": metrics,
                                }
                            )
                        )
                        state["completed"][key] = digest(record)
            (root / "run.json").write_text(json.dumps(state))
            result, hashes, grids = inspect(report, root)
            self.assertEqual(len(hashes), 37)
            self.assertEqual(result["flow"]["100"]["aggregate"]["quality"]["mean"], 1.0)
            self.assertEqual(grids["flow-e100"]["fail"], [])
            path.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "integrity mismatch"):
                inspect(report, root)
