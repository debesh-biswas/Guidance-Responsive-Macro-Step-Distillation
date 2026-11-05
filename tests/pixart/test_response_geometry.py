"""Analytic regressions for the frozen E17 diagnostic, with no pretrained models."""

from __future__ import annotations
import unittest
import torch
import tempfile
import json
from pathlib import Path
from guidance_benchmark.core.io import file_sha256
from guidance_benchmark.pixart.response.storage import Artifacts
from guidance_benchmark.pixart.response_geometry_run import (
    ReadOnlyArtifacts,
    admission,
    saved_score,
    case_record,
    qa_gate,
    replicate_seed,
    records_from,
)
from guidance_benchmark.pixart.response_geometry import (
    fractional_mask,
    geometry,
    gradient_conflict,
    spearman,
    summarize,
)


class GeometryTests(unittest.TestCase):
    def test_tail_amplification_can_reverse_endpoint_mse_ranking(self) -> None:
        zero = torch.zeros(1, 1, 2, 2)
        a = zero.clone()
        a[0, 0, 0, 0] = 0.1
        b = zero.clone()
        b[0, 0, 0, 1] = 0.5
        scale = torch.tensor([[[[10.0, 1.0], [1.0, 1.0]]]])
        r = geometry(
            {"a": a, "b": b}, zero, lambda x: x * scale, [0.0, 0.0, 512.0, 512.0]
        )
        self.assertLess(r["a"]["endpoint_mse"], r["b"]["endpoint_mse"])
        self.assertGreater(r["a"]["tail_mse"], r["b"]["tail_mse"])
        self.assertAlmostEqual(r["a"]["amplification"], 100.0, places=4)
        self.assertLess(r["a"]["taylor_residual"], 1e-5)

    def test_consistent_derivative_does_not_hide_nonlinear_residual(self) -> None:
        one = torch.ones(1, 1, 2, 2)
        r = geometry(
            {"a": 2 * one}, one, lambda x: x.square(), [0.0, 0.0, 512.0, 512.0]
        )["a"]
        self.assertAlmostEqual(r["taylor_residual"], 1 / 3, places=5)
        self.assertTrue(r["fd_reliable"])

    def test_fractional_box_weights_preserve_partial_cells(self) -> None:
        m = fractional_mask([128.0, 0.0, 384.0, 256.0], 2, 2)
        torch.testing.assert_close(m, torch.tensor([[[[0.5, 0.5], [0.0, 0.0]]]]))
        for box in [
            [0.0, 0.0, 0.0, 1.0],
            [-1.0, 0.0, 1.0, 1.0],
            [0.0, 0.0, 513.0, 512.0],
        ]:
            with self.assertRaises(ValueError):
                fractional_mask(box, 2, 2)

    def test_combined_gradient_can_increase_box_objective(self) -> None:
        x = torch.zeros(1, requires_grad=True)
        r = gradient_conflict(
            {
                "response": (x - 1).square().mean(),
                "final": 0 * x.sum(),
                "box": (x + 1).square().mean(),
            },
            x,
            {"final": 1.0, "box": 0.25},
        )
        self.assertAlmostEqual(r["box_combined_dot"], -3.0)
        self.assertTrue(r["box_conflict"])
        self.assertIsNone(r["cosines"]["response_final"])
        self.assertAlmostEqual(r["cosines"]["response_box"], -1.0)

    def test_detached_or_nonfinite_objectives_reject(self) -> None:
        x = torch.ones(1, requires_grad=True)
        with self.assertRaises(ValueError):
            gradient_conflict(
                {"response": x.sum().detach(), "final": x.sum(), "box": x.sum()},
                x,
                {"final": 1.0, "box": 1.0},
            )
        with self.assertRaises(ValueError):
            geometry(
                {"a": x.reshape(1, 1, 1, 1) * float("nan")},
                x.reshape(1, 1, 1, 1),
                lambda z: z,
                [0.0, 0.0, 512.0, 512.0],
            )

    def test_zero_error_has_no_invented_amplification(self) -> None:
        x = torch.zeros(1, 1, 2, 2)
        r = geometry({"a": x}, x, lambda z: z, [0.0, 0.0, 512.0, 512.0])["a"]
        self.assertIsNone(r["amplification"])
        self.assertEqual(r["tail_mse"], 0.0)

    def test_spearman_ties_and_undefined_variance(self) -> None:
        self.assertAlmostEqual(spearman([1.0, 1.0, 3.0], [2.0, 2.0, 0.0]), -1.0)
        self.assertIsNone(spearman([1.0, 1.0], [2.0, 3.0]))
        with self.assertRaises(ValueError):
            spearman([1.0, float("nan")], [2.0, 3.0])

    def test_tiny_pipeline_and_missing_case_remains_incomplete(self) -> None:
        records = []
        for rep in range(3):
            x = torch.zeros(1, 1, 2, 2)
            methods = geometry(
                {
                    "tdm_scalar": x + 1,
                    "tdm_residual_mse": x + 0.5,
                    "tdm_residual_joint": x + 0.25,
                },
                x,
                lambda z: 2 * z,
                [0.0, 0.0, 512.0, 512.0],
            )
            for m in methods.values():
                m["saved_iou"] = 0.5
                m["saved_clip"] = 0.3
                m["saved_detection_count"] = 1
            records.append(
                dict(
                    phase="geometry",
                    replicate=rep,
                    image_id=42,
                    status="complete",
                    methods=methods,
                )
            )
            for snapshot in ["warm", "joint"]:
                y = torch.zeros(1, requires_grad=True)
                g = gradient_conflict(
                    {
                        "response": (y - 1).square().mean(),
                        "final": y.square().mean(),
                        "box": (y + 1).square().mean(),
                    },
                    y,
                    {"final": 1.0, "box": 0.25},
                )
                records.append(
                    dict(
                        phase="conflict",
                        replicate=rep,
                        image_id=42,
                        snapshot=snapshot,
                        status="complete",
                        metrics=g,
                    )
                )
        cfg = dict(
            replicates=[0, 1, 2],
            development_rows=1,
            training_conflict_rows=1,
            gradient_conflict_fraction=0.25,
        )
        report = summarize(records, cfg)
        self.assertTrue(report["complete"])
        self.assertEqual(report["requested"], 9)
        self.assertAlmostEqual(
            report["replicates"][0]["methods"]["tdm_scalar"]["saved_clip"]["mean"], 0.3
        )
        self.assertAlmostEqual(
            report["replicates"][0]["gradient_conflicts"]["joint"]["statistics"][
                "cosines.response_box"
            ]["mean"],
            -1.0,
        )
        self.assertTrue(report["gradient_conflict_consistent"])
        self.assertFalse(report["geometry_consistent"])
        self.assertFalse(summarize(records[:-1], cfg)["complete"])

    def test_readonly_artifacts_reject_missing_and_writes(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "missing"
            with self.assertRaises(ValueError):
                ReadOnlyArtifacts(p)
            self.assertFalse(p.exists())
            a = Artifacts(Path(t) / "existing", {"source": "test"})
            a.write("one", "npz", {"x": torch.ones(1).numpy()})
            r = ReadOnlyArtifacts(a.root)
            self.assertEqual(float(r.read("one", "npz")["x"][0]), 1.0)
            with self.assertRaises(ValueError):
                r.write("two", "npz", {})

    def test_score_authenticates_row_and_commit_chain(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            p = root / "units/7/42/a"
            p.parent.mkdir(parents=True)
            row = {"image_id": 42, "caption_id": 17, "prompt": "fixed"}
            gp = Path(str(p) + ".generated.json")
            gp.write_text(
                json.dumps(
                    dict(
                        row=row,
                        conditioning_row=row,
                        method="a",
                        noise_seed=3398419754500515209,
                        response_mse=0.2,
                    )
                )
            )
            ptr = Path(str(p) + ".generated.commit.json")
            ptr.write_text(json.dumps({".generated.json": file_sha256(gp)}))
            score = Path(str(p) + ".scored.json")
            score.write_text(json.dumps(dict(max_target_iou=0.3)))
            Path(str(p) + ".scored.commit.json").write_text(
                json.dumps(
                    {
                        ".generated.commit.json": file_sha256(ptr),
                        ".scored.json": file_sha256(score),
                    }
                )
            )
            self.assertEqual(
                saved_score(root, 7, row, "a")["score"]["max_target_iou"], 0.3
            )
            score.write_text("{}")
            with self.assertRaises(ValueError):
                saved_score(root, 7, row, "a")

    def test_admission_counts_all_cases_and_rejects_overrun(self) -> None:
        cfg = dict(
            replicates=[0, 1, 2],
            development_rows=64,
            training_conflict_rows=16,
            safety_multiplier=1.5,
            finish_reserve_seconds=120,
            admission_seconds=2100,
        )
        self.assertEqual(admission(10.0, 1.0, 2.0, cfg)["projected_seconds"], 706.0)
        with self.assertRaises(ValueError):
            admission(10.0, 100.0, 2.0, cfg)

    def test_case_resume_and_qa_gate_reject_changed_identity_or_empty_suite(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            store = Artifacts(root / "cases", {"code": "x"})
            calls = []

            def compute() -> dict:
                calls.append(1)
                return {"metric": 3.0}

            identity = dict(phase="geometry", replicate=0, image_id=42)
            one = case_record(store, "a", identity, compute)
            two = case_record(store, "a", identity, compute)
            self.assertEqual(one, two)
            self.assertEqual(calls, [1])
            with self.assertRaises(ValueError):
                case_record(store, "a", dict(identity, image_id=43), compute)
            qa = root / "verification/x"
            qa.mkdir(parents=True)
            log = qa / "full-suite.log"
            log.write_text("fixture")
            value = dict(
                status="passed",
                exit_code=0,
                commit="x",
                tests=0,
                log=str(log),
                log_sha256=file_sha256(log),
            )
            (qa / "verification.json").write_text(json.dumps(value))
            with self.assertRaises(ValueError):
                qa_gate(root, "x", 345)
            value["tests"] = 351
            (qa / "verification.json").write_text(json.dumps(value))
            qa_gate(root, "x", 345)

    def test_student_seed_comes_from_nested_frozen_replicate(self) -> None:
        config = dict(replicate=0, replicates=[dict(index=0, student_seed=9601)])
        self.assertEqual(replicate_seed(config, 0), 9601)
        with self.assertRaises(ValueError):
            replicate_seed(config, 1)

    def test_corrupt_or_uncommitted_cases_preserve_bytes_and_report_failure(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as t:
            store = Artifacts(Path(t), {"code": "x"})
            ident = dict(phase="geometry", replicate=0, image_id=42)
            case_record(store, "cases/geometry/0/42", ident, lambda: dict(methods={}))
            payload = store.path("cases/geometry/0/42", ".pt")
            payload.write_bytes(b"broken")
            got = case_record(
                store, "cases/geometry/0/42", ident, lambda: dict(unexpected=True)
            )
            self.assertEqual(got["status"], "failed")
            self.assertEqual(payload.read_bytes(), b"broken")
            self.assertEqual(records_from(store)[0]["status"], "failed")
            orphan = store.path("cases/geometry/0/43", ".pt")
            orphan.write_bytes(b"partial")
            got = case_record(
                store,
                "cases/geometry/0/43",
                dict(ident, image_id=43),
                lambda: dict(unexpected=True),
            )
            self.assertEqual(got["status"], "failed")
            self.assertEqual(orphan.read_bytes(), b"partial")
            self.assertEqual(len(records_from(store)), 2)
            self.assertTrue(all(r["status"] == "failed" for r in records_from(store)))

    def test_fatal_gpu_failures_stop_instead_of_repeating(self) -> None:
        from guidance_benchmark.pixart.response_geometry_run import fatal_gpu_error

        for text in [
            "CUDA out of memory",
            "CUBLAS_STATUS_EXECUTION_FAILED",
            "device-side assert triggered",
        ]:
            self.assertTrue(fatal_gpu_error(RuntimeError(text)))
        self.assertFalse(fatal_gpu_error(ValueError("invalid rectangle")))


if __name__ == "__main__":
    unittest.main()
