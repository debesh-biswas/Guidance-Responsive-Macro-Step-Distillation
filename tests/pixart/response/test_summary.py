"""Scientific closure must distinguish MSE improvement from a control pass."""

from __future__ import annotations
import importlib
import unittest


class SummaryTests(unittest.TestCase):
    def test_lower_mse_cannot_hide_failed_csr(self) -> None:
        module = importlib.import_module(
            "experiments.E11-pixart-window-response.summarize"
        )
        methods = {
            name: dict(
                complete=True,
                mse=mse,
                csr=csr,
                gain=csr - 0.1,
                clip_ratio=1.0,
                kid_excess=0.0,
                per_seed=[dict(seed=s, mse=mse, csr=csr) for s in (1, 2, 3)],
            )
            for name, mse, csr in [
                ("unguided", 0.1, 0.1),
                ("identity", 0.09, 0.2),
                ("scalar", 0.07, 0.32),
                ("learned", 0.06, 0.28),
                ("oracle", 0.0, 0.7),
            ]
        }
        result = module.summary(
            dict(
                status="development_response_failed",
                methods=methods,
                calibration=dict(gain=0.1, kid_allowance=0.01),
                candidate=dict(epoch=30),
            )
        )
        self.assertTrue(result["gates"]["mse_below_scalar"])
        self.assertFalse(result["gates"]["csr_above_scalar"])
        self.assertFalse(result["gates"]["absolute_csr"])
        self.assertFalse(result["confirmation_eligible"])
        self.assertAlmostEqual(result["methods"]["learned"]["csr"]["std"], 0.0)
