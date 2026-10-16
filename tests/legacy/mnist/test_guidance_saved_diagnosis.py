"""Static saved-array fixtures only: no teacher, evaluator or MNIST data."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np

from guidance_benchmark.legacy.mnist.guidance_saved_diagnosis import (
    digest_bytes,
    frozen_gate,
    inspect,
    paired,
    read_unit,
    render,
    summarize,
)
from guidance_benchmark.legacy.mnist.mnist_saved_diagnosis import digest


def arrays() -> dict[str, np.ndarray]:
    targets = np.arange(10)[np.random.default_rng(1201).permutation(10)]
    return dict(
        raw_images=np.zeros((10, 32, 32)),
        confidence=np.ones(10),
        evaluator_class=(targets + 1) % 10,
        targets=targets,
        quality_proxy=np.ones(10, bool),
        success_proxy=np.zeros(10, bool),
        in_pixel_manifold=np.ones(10, bool),
        sample_ids=np.array([f"e8-development-{i:06d}" for i in range(10)]),
    )


def metrics(a: dict[str, np.ndarray]) -> dict[str, Any]:
    confident = a["confidence"] >= 0.5
    member = a["in_pixel_manifold"]
    return dict(
        count=10,
        quality_proxy_rate=float(a["quality_proxy"].mean()),
        CSR_proxy=float(a["success_proxy"].mean()),
        pixel_precision_proxy=float(member.mean()),
        pixel_recall_proxy=0.9,
        target_class_rate=float((a["evaluator_class"] == a["targets"]).mean()),
        confidence_pass_rate=float(confident.mean()),
        confidence_only_reject=float((~confident & member).mean()),
        membership_only_reject=float((confident & ~member).mean()),
        both_reject=float((~confident & ~member).mean()),
        class_fractions=(np.bincount(a["evaluator_class"], minlength=10) / 10).tolist(),
    )


class GuidanceDiagnosisTests(unittest.TestCase):
    def test_paired_loss_strata_target_success_and_alignment(self) -> None:
        control, guided = arrays(), arrays()
        guided["confidence"][[0, 2]] = 0.1
        guided["in_pixel_manifold"][[1, 2]] = False
        guided["quality_proxy"][:3] = False
        guided["evaluator_class"][3] = guided["targets"][3]
        guided["success_proxy"][3] = True
        guided["raw_images"] += 0.2
        result = paired(control, guided, 0.5)
        self.assertAlmostEqual(result["quality_lost"], 0.3)
        self.assertAlmostEqual(result["quality_gained"], 0)
        self.assertAlmostEqual(result["CSR_gained"], 0.1)
        for name in ("confidence_only_reject", "membership_only_reject", "both_reject"):
            self.assertAlmostEqual(result[f"quality_lost_to_{name}"], 0.1)
        self.assertAlmostEqual(result["endpoint_pixel_RMS"], 0.2)
        self.assertAlmostEqual(result["delta_quality_proxy"], -0.3)
        guided["sample_ids"][0] = "wrong"
        with self.assertRaisesRegex(ValueError, "paired target/sample-ID"):
            paired(control, guided, 0.5)

    def test_sample_std_and_unrounded_frozen_gate(self) -> None:
        result = summarize([{"quality": 0.0}, {"quality": 1.0}, {"quality": 2.0}])
        self.assertEqual(result["quality"], {"mean": 1.0, "std": 1.0})
        config = dict(
            minimum_quality=0.8,
            minimum_class_fraction=0.01,
            csr_gain=0.1,
            quality_margin=0.02,
        )
        base = {
            "quality_proxy_rate": {"mean": 0.81},
            "CSR_proxy": {"mean": 0.1},
            "class_fractions": {"mean": [0.1] * 10},
        }
        arm = base | {
            "quality_proxy_rate": {"mean": 0.8 - 1e-9},
            "CSR_proxy": {"mean": 0.2},
        }
        decision = frozen_gate(arm, base, config)
        self.assertFalse(decision["quality_floor"])
        self.assertTrue(decision["csr_gain"])
        self.assertFalse(decision["passed"])

    def test_complete_static_saved_reader_and_hash_config_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "units").mkdir()
            report_path = root / "report.json"
            manifest_path = root / "pins.json"
            config = {
                "guidance_times": [0.3, 0.5, 0.7],
                "strengths": [0.005, 0.02, 0.05, 0.1],
                "minimum_quality": 0.8,
                "minimum_class_fraction": 0.01,
                "csr_gain": 0.1,
                "quality_margin": 0.02,
            }
            report = {
                "experiment": "E9",
                "scheduler_job_id": "fixture",
                "git_commit": "fixture",
                "provenance": {"threshold": 0.5, "metrics_config": config},
                "training": {"flow": {"snapshots": {"150": {"sha256": "teacher"}}}},
                "development": {
                    "flow": {
                        "selected_teacher": {"epoch": 150, "steps": 100},
                        "unguided": [],
                        "guided": [],
                    },
                    "diffusion": {"unguided": []},
                },
            }
            state = {"provenance": report["provenance"], "completed": {}}
            pins = {}
            for tau, strength in [(None, 0.0)] + [
                (t, s) for t in config["guidance_times"] for s in config["strengths"]
            ]:
                name = "unguided" if tau is None else f"t{tau:g}-s{strength:g}"
                a = arrays()
                m = metrics(a)
                arm = {
                    "epoch": 150,
                    "steps": 100,
                    "tau": tau,
                    "strength": strength,
                    "seeds": [131, 137, 139],
                    "per_seed": [m] * 3,
                    "aggregate": {
                        "quality_proxy_rate": {"mean": 1.0},
                        "CSR_proxy": {"mean": 0.0},
                        "class_fractions": {"mean": [0.1] * 10},
                    },
                }
                report["development"]["flow"][
                    "unguided" if tau is None else "guided"
                ].append(arm)
                for seed in arm["seeds"]:
                    key = f"development-flow-e150-n100-{name}-{seed}"
                    path = root / "units" / f"{key}.npz"
                    np.savez(path, **a)
                    unit_config = {
                        "phase": "development",
                        "family": "flow",
                        "epoch": 150,
                        "steps": 100,
                        "tau": tau,
                        "strength": strength,
                        "seed": seed,
                        "threshold": 0.5,
                        "teacher_sha256": "teacher",
                        "target_sha256": digest_bytes(a["targets"]),
                    }
                    record = {
                        "config": unit_config,
                        "metrics": m,
                        "artifact_sha256": digest(path),
                    }
                    path.with_suffix(".json").write_text(json.dumps(record))
                    state["completed"][key] = digest(path.with_suffix(".json"))
                    pins[str(path)] = digest(path)
                    pins[str(path.with_suffix(".json"))] = digest(
                        path.with_suffix(".json")
                    )
            report_path.write_text(json.dumps(report))
            (root / "run.json").write_text(json.dumps(state))
            pins[str(report_path)] = digest(report_path)
            pins[str(root / "run.json")] = digest(root / "run.json")
            manifest_path.write_text(json.dumps({"artifact_sha256": pins}))
            result, loaded = inspect(report_path, root, manifest_path)
            self.assertEqual(len(result["results"]), 13)
            self.assertEqual(len(loaded), 13)
            self.assertIn("n/a: unguided control", render(result))
            self.assertEqual(result["results"][1]["paired"]["quality_lost"]["mean"], 0)
            with self.assertRaisesRegex(ValueError, "config/report"):
                read_unit(
                    path,
                    expected_config=unit_config | {"seed": 999},
                    metrics=m,
                    state=state,
                    pins=pins,
                )
            path.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "array integrity"):
                inspect(report_path, root, manifest_path)
