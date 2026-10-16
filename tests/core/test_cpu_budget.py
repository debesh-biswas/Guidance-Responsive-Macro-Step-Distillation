import json
import os
import subprocess
import sys
import unittest
from unittest.mock import patch

from guidance_benchmark.core.cpu_budget import configure_cpu_budget


class CpuBudgetTests(unittest.TestCase):
    def test_invalid_and_scheduler_limits_fail_before_changes(self):
        for value in (0, 9, -1, True, 2.5):
            with self.assertRaises(ValueError):
                configure_cpu_budget(value)
        with patch.dict(os.environ, {"NSLOTS": "1"}):
            with self.assertRaisesRegex(ValueError, "scheduler allocation"):
                configure_cpu_budget(2)

    def test_guard_caps_affinity_all_pools_and_interop(self):
        child = subprocess.run(
            [sys.executable, "scripts/e8_cpu_guard.py", "--cores", "2", "--probe"],
            check=True,
            text=True,
            capture_output=True,
        )
        budget = json.loads(child.stdout)
        self.assertLessEqual(budget["cores"], 2)
        self.assertLessEqual(len(budget["affinity"]), 2)
        self.assertEqual(budget["torch_threads"], budget["cores"])
        self.assertEqual(budget["torch_interop_threads"], 1)
        self.assertTrue(
            all(
                int(value) == budget["cores"]
                for value in budget["thread_environment"].values()
            )
        )
