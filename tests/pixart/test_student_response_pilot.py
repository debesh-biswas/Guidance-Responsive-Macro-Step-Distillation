"""Synthetic E13 interval/recovery checks; no pretrained model constructors."""

from __future__ import annotations
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch


class Scheduler:
    alphas_cumprod = torch.linspace(0.999, 0.01, 1000)

    class Config:
        prediction_type = "epsilon"

    config = Config()

    def add_noise(
        self, clean: torch.Tensor, eps: torch.Tensor, times: torch.Tensor
    ) -> torch.Tensor:
        a = self.alphas_cumprod.to(clean.device)[times].reshape(-1, 1, 1, 1)
        return a.sqrt() * clean + (1 - a).sqrt() * eps


class Model:
    def __call__(self, x: torch.Tensor, **kwargs: object) -> tuple[torch.Tensor]:
        return (torch.cat((x * 0.03, torch.zeros_like(x)), dim=1),)


class StudentResponseTests(unittest.TestCase):
    def test_step_path_matches_pinned_upstream(self) -> None:
        from guidance_benchmark.pixart.student_response.core import student_path
        from guidance_benchmark.pixart.layout.backends import reference_sampler

        noise = torch.linspace(-1, 1, 4 * 8 * 8).reshape(1, 4, 8, 8).half()

        def predict(x: torch.Tensor, t: int) -> torch.Tensor:
            return x * 0.03

        actual = student_path(noise, Scheduler(), predict, (899, 674, 449, 224))
        expected = reference_sampler()(
            Model(),
            Scheduler(),
            noise,
            noise,
            torch.zeros(1),
            torch.zeros(1),
            steps=4,
            total_steps=900,
        )
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        s674 = student_path(noise, Scheduler(), predict, (899,))
        s449 = student_path(s674, Scheduler(), predict, (674,))
        torch.testing.assert_close(
            student_path(s449, Scheduler(), predict, (449, 224)), actual, atol=0, rtol=0
        )

    def test_pair_target_is_teacher_difference_and_first_input_only(self) -> None:
        from guidance_benchmark.pixart.student_response.core import teacher_pair

        state = torch.ones(1, 4, 8, 8).half()

        def predict(x: torch.Tensor, t: int) -> torch.Tensor:
            return x * 0.03

        def objective(x: torch.Tensor, t: int) -> torch.Tensor:
            return x.float().square().mean()

        values, record = teacher_pair(state, Scheduler(), predict, objective)
        self.assertEqual(values["state"].shape, (4, 8, 8))
        np.testing.assert_allclose(
            values["unguided"] + values["response"], values["guided"], atol=1e-6
        )
        self.assertEqual(record["backwards"], 5)
        self.assertEqual(record["first_nudge_time"], 674)
        self.assertFalse(np.array_equal(values["delta"], values["response"]))

    def test_epoch_recovery_matches_and_rejects_corruption(self) -> None:
        from guidance_benchmark.pixart.student_response.core import fit, compare_state
        from guidance_benchmark.pixart.response.storage import Artifacts

        cfg = dict(
            channels=8,
            blocks=1,
            adapter_seed=9703,
            epochs=2,
            batch=2,
            lr=2e-4,
            weight_decay=0.01,
            clip=1.0,
        )
        pair = dict(
            state=np.ones((4, 4, 4), np.float32),
            delta=np.ones((4, 4, 4), np.float32) * 0.01,
            response=np.ones((4, 4, 4), np.float32) * 0.05,
        )
        with tempfile.TemporaryDirectory() as tmp:
            a = Artifacts(Path(tmp) / "full", dict(fixture=True))
            b = Artifacts(Path(tmp) / "resume", dict(fixture=True))
            full = fit(a, cfg, [pair] * 3, [pair], "cpu")
            fit(b, cfg, [pair] * 3, [pair], "cpu", until=1)
            resumed = fit(b, cfg, [pair] * 3, [pair], "cpu")
            compare_state(full, resumed)
            with self.assertRaises(ValueError):
                fit(b, dict(cfg, lr=0.01), [pair] * 3, [pair], "cpu")
            path = b.path("training/epoch-002", ".pt")
            path.write_bytes(path.read_bytes() + b"corrupt")
            with self.assertRaises(ValueError):
                fit(b, cfg, [pair] * 3, [pair], "cpu")

    def test_new_development_partition_excludes_reserved_prefix(self) -> None:
        from guidance_benchmark.pixart.student_response.core import partition

        rows = [dict(image_id=i) for i in range(1281)]
        split = partition(rows)
        self.assertEqual(
            [x["image_id"] for x in split["train"]], list(range(512, 1024))
        )
        self.assertEqual(
            [x["image_id"] for x in split["development"]], list(range(1216, 1280))
        )
        with self.assertRaises(ValueError):
            partition(rows[:1279])

    def test_noise_namespace_is_separate_and_reproducible(self) -> None:
        from guidance_benchmark.pixart.student_response.core import noise_seed

        row = dict(image_id=1, caption_id=2)
        self.assertEqual(noise_seed("train", 9101, row), noise_seed("train", 9101, row))
        self.assertNotEqual(
            noise_seed("train", 9101, row), noise_seed("development", 9101, row)
        )

    def test_failed_gpu_precondition_has_terminal_metadata(self) -> None:
        import os
        import json
        from unittest.mock import patch
        from guidance_benchmark.pixart.student_response import run

        old = Path.cwd()
        with tempfile.TemporaryDirectory() as tmp:
            try:
                os.chdir(tmp)

                def git(args: list[str], **kwargs: object) -> str:
                    return "fixture" if "rev-parse" in args else ""

                with (
                    patch("sys.argv", ["pilot", "--expected-commit", "fixture"]),
                    patch.dict(
                        os.environ,
                        dict(
                            JOB_ID="fixture",
                            NSLOTS="8",
                            E13_PILOT_APPROVED="1",
                            E13_PROJECT="cs599bg",
                        ),
                    ),
                    patch.object(run.subprocess, "check_output", side_effect=git),
                    patch.object(run.torch.cuda, "is_available", return_value=False),
                ):
                    with self.assertRaisesRegex(ValueError, "GPU allocation"):
                        run.main()
                value = json.loads(
                    Path("results/E13-student-response-pilot/run.json").read_text()
                )
                self.assertEqual(value["status"], "failed")
                self.assertIn("end", value)
            finally:
                os.chdir(old)

    def test_tiny_cpu_end_to_end(self) -> None:
        from guidance_benchmark.pixart.student_response.smoke import smoke

        with tempfile.TemporaryDirectory() as tmp:
            result = smoke(Path(tmp))
            self.assertEqual(result["images"], 5)
            self.assertTrue(result["recovery"])
            self.assertEqual(result["epochs"], 2)

    def test_one_allocation_admission_preserves_attempt_history(self) -> None:
        import json
        from guidance_benchmark.pixart.student_response.run import admit_allocation

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = admit_allocation(root, "first-job", "source")
            (root / "run.json").write_text(
                json.dumps(dict(job_id="first-job", status="resume_ready"))
            )
            self.assertEqual(admit_allocation(root, "first-job", "source"), first)
            self.assertEqual(len(list((root / "attempts").glob("*.json"))), 1)
            before = (root / "run.json").read_bytes()
            with self.assertRaises(PermissionError):
                admit_allocation(root, "another-job", "source")
            with self.assertRaises(PermissionError):
                admit_allocation(root, "first-job", "other-source")
            self.assertEqual((root / "run.json").read_bytes(), before)

    def test_registered_input_hash_rejects_changed_content(self) -> None:
        import hashlib
        from guidance_benchmark.pixart.student_response.inputs import load

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.json"
            path.write_text('{"fixed":true}')
            expected = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertTrue(load(path, expected)["fixed"])
            path.write_text('{"fixed":false}')
            with self.assertRaisesRegex(ValueError, "integrity mismatch"):
                load(path, expected)

    def test_nominal_48gb_l40s_is_not_rejected_as_47gib(self) -> None:
        from guidance_benchmark.pixart.student_response.core import (
            validate_gpu_capacity,
        )

        recorded_l40s_bytes = 47695921152
        result = validate_gpu_capacity(recorded_l40s_bytes)
        self.assertEqual(result["nominal_class_min_gb"], 48)
        self.assertAlmostEqual(result["visible_memory_gib"], 44.4202880859375)
        for small in (0, 24 * 1024**3, 40 * 1024**3):
            with self.assertRaises(ValueError):
                validate_gpu_capacity(small)
        self.assertGreater(
            validate_gpu_capacity(80 * 1024**3)["visible_memory_gib"], 44
        )

    def test_actual_l40s_capacity_reaches_pilot_body(self) -> None:
        import os
        import json
        from types import SimpleNamespace
        from unittest.mock import patch
        from guidance_benchmark.pixart.student_response import run

        old = Path.cwd()
        with tempfile.TemporaryDirectory() as tmp:
            try:
                os.chdir(tmp)

                def git(args: list[str], **kwargs: object) -> str:
                    return "fixture" if "rev-parse" in args else ""

                cfg = dict(adapter_seed=9703)
                with (
                    patch("sys.argv", ["pilot", "--expected-commit", "fixture"]),
                    patch.dict(
                        os.environ,
                        dict(
                            JOB_ID="fixture",
                            NSLOTS="8",
                            E13_PILOT_APPROVED="1",
                            E13_PROJECT="cs599bg",
                        ),
                    ),
                    patch.object(run.subprocess, "check_output", side_effect=git),
                    patch.object(run.torch.cuda, "is_available", return_value=True),
                    patch.object(
                        run.torch.cuda, "get_device_name", return_value="NVIDIA L40S"
                    ),
                    patch.object(
                        run.torch.cuda,
                        "get_device_properties",
                        return_value=SimpleNamespace(total_memory=47695921152),
                    ),
                    patch.object(run.torch.cuda, "manual_seed_all"),
                    patch.object(run.torch, "manual_seed"),
                    patch.object(run.np.random, "seed"),
                    patch.object(run.random, "seed"),
                    patch.object(run.torch, "use_deterministic_algorithms"),
                    patch.object(run, "load", return_value=cfg),
                    patch.object(
                        run, "execute", return_value=dict(status="pilot_completed")
                    ) as execute,
                ):
                    run.main()
                    execute.assert_called_once()
                result = json.loads(
                    Path("results/E13-student-response-pilot/run.json").read_text()
                )
                self.assertEqual(result["status"], "pilot_completed")
            finally:
                os.chdir(old)

    def test_replacement_admission_preserves_original_and_checks_budget(self) -> None:
        import os
        import json
        import hashlib
        from unittest.mock import patch
        from guidance_benchmark.pixart.student_response import run

        old = Path.cwd()
        with tempfile.TemporaryDirectory() as tmp:
            try:
                os.chdir(tmp)
                base = Path("results/E13-student-response-pilot")
                base.mkdir(parents=True)
                original = base / "run.json"
                original.write_text(json.dumps(dict(job_id="8406162", status="failed")))
                unit = Path("spec")
                unit.mkdir()
                account = dict(
                    job_id="8406162",
                    exit_status=1,
                    allocated_seconds=20,
                    application_record_sha256=hashlib.sha256(
                        original.read_bytes()
                    ).hexdigest(),
                )
                proposal = dict(
                    status="approved_replacement_only",
                    original_job_id="8406162",
                    original_allocated_seconds=20,
                    original_approved_total_gpu_seconds=3600,
                    additional_allocations_proposed=1,
                    replacement_walltime_seconds=3540,
                    required_separate_attempt_root=str(base / "attempt-2"),
                )
                (unit / "accounting-8406162.json").write_text(json.dumps(account))
                plan = unit / "replacement-proposal.json"
                plan.write_text(json.dumps(proposal))
                before = original.read_bytes()
                with patch.object(run, "UNIT", unit):
                    policy = run.execution_policy(base / "attempt-2")
                    self.assertEqual(policy["walltime_seconds"], 3540)
                    target = base / "attempt-2"
                    target.mkdir()
                    admitted = run.admit_allocation(
                        target, "replacement", "source", maximum_seconds=3540
                    )
                    self.assertEqual(admitted["maximum_seconds"], 3540)
                    with self.assertRaises(PermissionError):
                        run.admit_allocation(
                            target, "third-job", "source", maximum_seconds=3540
                        )
                    with self.assertRaises(PermissionError):
                        run.execution_policy(base / "attempt-3")
                    with self.assertRaises(ValueError):
                        run.execution_policy(base / "attempt-4")
                    self.assertEqual(original.read_bytes(), before)
                    plan.write_text(
                        json.dumps(
                            dict(
                                proposal,
                                status="requires_explicit_approval_not_submitted",
                            )
                        )
                    )
                    with self.assertRaises(PermissionError):
                        run.execution_policy(target)
                    plan.write_text(json.dumps(proposal))
                    original.write_text("{}")
                    with self.assertRaises(ValueError):
                        run.execution_policy(target)
                self.assertEqual(
                    before, json.dumps(dict(job_id="8406162", status="failed")).encode()
                )
            finally:
                os.chdir(old)

    def test_third_attempt_requires_own_approval_and_both_failed_ledgers(
        self,
    ) -> None:
        import os
        import json
        import hashlib
        from unittest.mock import patch
        from guidance_benchmark.pixart.student_response import run

        old = Path.cwd()
        with tempfile.TemporaryDirectory() as tmp:
            try:
                os.chdir(tmp)
                base = Path("results/E13-student-response-pilot")
                (base / "attempt-2").mkdir(parents=True)
                unit = Path("spec")
                unit.mkdir()
                for job, record, seconds in (
                    ("8406162", base / "run.json", 20.0),
                    ("8412526", base / "attempt-2" / "run.json", 25.0),
                ):
                    record.write_text(json.dumps(dict(job_id=job, status="failed")))
                    (unit / f"accounting-{job}.json").write_text(
                        json.dumps(
                            dict(
                                job_id=job,
                                exit_status=1,
                                allocated_seconds=seconds,
                                application_record_sha256=hashlib.sha256(
                                    record.read_bytes()
                                ).hexdigest(),
                            )
                        )
                    )
                proposal = dict(
                    status="approved_third_attempt_only",
                    additional_allocations_proposed=1,
                    bulk_training_authorized=False,
                    prior_job_ids=["8406162", "8412526"],
                    prior_allocated_seconds=45.0,
                    original_approved_total_gpu_seconds=3600,
                    attempt_walltime_seconds=3540,
                    required_separate_attempt_root=str(base / "attempt-3"),
                )
                plan = unit / "attempt3-proposal.json"
                target = base / "attempt-3"
                before = {
                    p: p.read_bytes()
                    for p in (base / "run.json", base / "attempt-2" / "run.json")
                }
                with patch.object(run, "UNIT", unit):
                    with self.assertRaises(PermissionError):
                        run.execution_policy(target)
                    plan.write_text(json.dumps(proposal))
                    policy = run.execution_policy(target)
                    self.assertEqual(policy["attempt"], 3)
                    self.assertEqual(policy["walltime_seconds"], 3540)
                    self.assertEqual(policy["prior_allocated_seconds"], 45.0)
                    target.mkdir()
                    run.admit_allocation(
                        target, "third", "source", maximum_seconds=3540
                    )
                    with self.assertRaises(PermissionError):
                        run.admit_allocation(
                            target, "fourth", "source", maximum_seconds=3540
                        )
                    for bad in (
                        dict(status="requires_explicit_approval"),
                        dict(bulk_training_authorized=True),
                        dict(additional_allocations_proposed=2),
                    ):
                        plan.write_text(json.dumps(dict(proposal, **bad)))
                        with self.assertRaises(PermissionError):
                            run.execution_policy(target)
                    for bad in (
                        dict(attempt_walltime_seconds=3600),
                        dict(prior_allocated_seconds=20.0),
                        dict(required_separate_attempt_root=str(base / "attempt-2")),
                    ):
                        plan.write_text(json.dumps(dict(proposal, **bad)))
                        with self.assertRaises(ValueError):
                            run.execution_policy(target)
                    plan.write_text(json.dumps(proposal))
                    (base / "attempt-2" / "run.json").write_text("{}")
                    with self.assertRaises(ValueError):
                        run.execution_policy(target)
                    (base / "attempt-2" / "run.json").write_bytes(
                        before[base / "attempt-2" / "run.json"]
                    )
                    self.assertEqual(run.execution_policy(target)["attempt"], 3)
                for p, data in before.items():
                    self.assertEqual(p.read_bytes(), data)
            finally:
                os.chdir(old)

    def test_launcher_overrides_stale_profile_cache_for_this_job_only(self) -> None:
        import os
        import sys
        import json
        import subprocess

        script = Path("scripts/active/run_e13_scc.sh").resolve()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / ".venv-t2i/bin/python"
            binary.parent.mkdir(parents=True)
            binary.write_text(
                f'#!{sys.executable}\nimport os,json\nfrom pathlib import Path\nPath("captured.json").write_text(json.dumps({{k:os.environ.get(k) for k in ("HF_HOME","HF_HUB_CACHE")}}))\n'
            )
            binary.chmod(0o755)
            expected = str(root / "new-cache")
            env = dict(
                os.environ,
                GRMD_REPO=str(root),
                HF_HOME="/old/profile/cache",
                HF_HUB_CACHE="/old/profile/cache",
                E13_HF_HOME=expected,
                E13_RUN_ROOT=str(root / "attempt-2"),
                E13_COMMIT="fixture",
                E13_PROJECT="cs599bg",
                E13_PILOT_APPROVED="1",
            )
            subprocess.run(
                ["bash", str(script)],
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )
            value = json.loads((root / "captured.json").read_text())
            self.assertEqual(value["HF_HOME"], expected)
            self.assertEqual(value["HF_HUB_CACHE"], expected + "/hub")
