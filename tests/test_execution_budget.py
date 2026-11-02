"""Invocation limits use actual allocation metadata; no scheduler/model calls."""

import unittest


class ExecutionBudgetTests(unittest.TestCase):
    def test_desktop_phase_caps_and_batch_defaults(self) -> None:
        from guidance_benchmark.core.execution_budget import validate_execution_budget

        for phase, cores in (("verification", 2), ("analysis", 4)):
            result = validate_execution_budget(
                True, 8, list(range(cores)), cores, 1, phase
            )
            self.assertEqual(result["execution_type"], "desktop")
            self.assertEqual(result["worker_cores"], cores)
            with self.assertRaises(ValueError):
                validate_execution_budget(
                    True, 8, list(range(cores + 1)), cores + 1, 1, phase
                )
        self.assertEqual(
            validate_execution_budget(False, 2, [0], 1, 1, "analysis")[
                "execution_type"
            ],
            "batch",
        )
        for args in (
            (False, 8, [0], 1, 1, "analysis"),
            (True, 2, [0], 1, 1, "analysis"),
            (True, 8, [0], 4, 1, "analysis"),
            (True, 8, [0], 1, 2, "analysis"),
        ):
            with self.assertRaises(ValueError):
                validate_execution_budget(*args)
