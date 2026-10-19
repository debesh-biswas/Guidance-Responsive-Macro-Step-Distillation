"""Execute the confirmation launcher with inert model/environment commands."""

from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path


class ConfirmationLauncherTests(unittest.TestCase):
    def invoke(self, missing: str | None = None) -> tuple[int, list[str]]:
        repo = Path(__file__).resolve().parents[3]
        script = repo / "scripts/active/run_e10_confirmation_scc.sh"
        with tempfile.TemporaryDirectory() as tmp:
            capture = Path(tmp) / "argv.txt"
            env = dict(
                os.environ,
                GRMD_REPO=str(repo),
                HF_HOME="/tmp/e10-fixture-cache",
                E10_CONFIRMATION_APPROVAL_REF="fixture-approval",
                E10_SELECTION_SHA256="a" * 64,
                E10_RUN_ROOT="results/fixture-never-created",
                E10_ARGV_CAPTURE=str(capture),
                NSLOTS="8",
            )
            env.pop("T2I_CUDA_MODULE", None)
            if missing:
                env.pop(missing)
            harness = """
source() { return 0; }
nvidia-smi() { return 0; }
python() { printf '%s\\n' "$@" > "$E10_ARGV_CAPTURE"; }
export -f source nvidia-smi python
bash "$1"
"""
            result = subprocess.run(
                ["bash", "-c", harness, "launcher-fixture", str(script)],
                env=env,
                cwd=repo,
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            return (
                result.returncode,
                capture.read_text().splitlines() if capture.exists() else [],
            )

    def test_passes_exact_confirmation_approval_and_sha(self) -> None:
        code, args = self.invoke()
        self.assertEqual(code, 0)
        self.assertEqual(
            args,
            [
                "scripts/e8_cpu_guard.py",
                "--cores",
                "8",
                "--module",
                "guidance_benchmark.pixart.layout.run",
                "--",
                "confirm",
                "--root",
                "results/fixture-never-created",
                "--approval-ref",
                "fixture-approval",
                "--selection-sha256",
                "a" * 64,
            ],
        )

    def test_missing_authorization_never_calls_python(self) -> None:
        for field in ("E10_CONFIRMATION_APPROVAL_REF", "E10_SELECTION_SHA256"):
            with self.subTest(field=field):
                code, args = self.invoke(field)
                self.assertNotEqual(code, 0)
                self.assertEqual(args, [])
