import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from guidance_benchmark.legacy.mnist.mnist import run_mnist
from guidance_benchmark.legacy.mnist.mnist_audit import (
    audit,
    components,
    inspect_saved,
    real_membership,
    real_quality_bounds,
)
from tests.legacy.mnist.test_mnist import fixture


class AuditTests(unittest.TestCase):
    def test_rejection_categories_partition_all_rows(self):
        result = components(
            np.array([1.0, 0.0, 1.0, 0.0, 1.0]),
            np.array([1, 1, 0, 0, 1], bool),
            np.array([1, 1, 1, 1, 0], bool),
            0.5,
        )
        self.assertEqual(sum(result["categories"].values()), 5)
        self.assertEqual(set(result["categories"].values()), {1})
        self.assertEqual(result["joint_quality"], 0.2)

    def test_bounds_do_not_assume_independence_and_gate_is_inclusive(self):
        bounds = real_quality_bounds(0.7, 0.99)
        self.assertAlmostEqual(bounds["joint_lower_bound"], 0.6405)
        self.assertEqual(
            bounds["interpretation"], "real_pixel_rejection_exceeds_quality_allowance"
        )
        self.assertEqual(
            real_quality_bounds(0.85, 1)["interpretation"],
            "real_proxy_lower_bound_meets_gate",
        )
        self.assertEqual(
            real_quality_bounds(0.80, 0.98)["interpretation"],
            "real_joint_quality_undetermined",
        )
        with self.assertRaises(ValueError):
            real_quality_bounds(float("nan"), 0.99)

    def test_cache_reuses_outputs_and_rejects_corruption(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = np.zeros((5, 28, 28), dtype=np.uint8)
            ids = np.arange(5)
            reference = torch.zeros(5, 256)
            radii = torch.zeros(5)
            args = dict(
                root=root,
                config={"fixed": True},
                device=torch.device("cpu"),
                batch_size=2,
            )
            first = real_membership(raw, ids, reference, radii, **args)
            with patch(
                "guidance_benchmark.legacy.mnist.mnist_audit.manifold_membership",
                side_effect=AssertionError("recomputed"),
            ):
                second = real_membership(raw, ids, reference, radii, **args)
            np.testing.assert_array_equal(first[0], second[0])
            with self.assertRaisesRegex(ValueError, "configuration"):
                real_membership(
                    raw, ids, reference, radii, **(args | {"config": {"fixed": False}})
                )
            (root / "real-000000.npz").write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "integrity"):
                real_membership(raw, ids, reference, radii, **args)

    def test_file_only_pipeline_never_calls_models_or_confirmation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = fixture(root)
            with patch(
                "guidance_benchmark.legacy.mnist.mnist.select_setting",
                return_value=None,
            ):
                e6 = run_mnist(**args)
            load = np.load

            def guarded(path, *a, **kw):
                if Path(path).name == "confirmation.npz":
                    raise AssertionError("confirmation opened")
                return load(path, *a, **kw)

            audit_args = dict(
                e6_path=args["report_path"],
                e6_root=args["results_root"],
                data_root=args["data_root"],
                output_root=root / "audit",
                spec=args["spec_path"],
                device_name="cpu",
                report_root=root / "reports",
            )
            with (
                patch("torch.load", side_effect=AssertionError("weights loaded")),
                patch("numpy.load", side_effect=guarded),
                patch(
                    "guidance_benchmark.legacy.mnist.mnist.generate",
                    side_effect=AssertionError("model called"),
                ),
            ):
                report = audit(**audit_args)
            self.assertEqual(report["real_development"]["count"], 20)
            self.assertTrue(
                (root / "reports/a5-mnist-quality-proxy-audit.png").exists()
            )
            first_unit = next((args["results_root"] / "units").glob("*.npz"))
            first_unit.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "artifact/report"):
                inspect_saved(e6, args["results_root"])
