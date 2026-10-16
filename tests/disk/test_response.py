import tempfile
import unittest
from pathlib import Path

import torch

from guidance_benchmark.disk.data import save_benchmark
from guidance_benchmark.disk.response import load_response, train_response
from guidance_benchmark.disk.teacher import train_teacher


class ResponseTrainingTests(unittest.TestCase):
    def test_tiny_response_run_saves_loadable_best_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_benchmark(
                root / "data", sizes={"train": 4, "validation": 4, "test": 4}
            )
            train_teacher(
                root / "data",
                root / "teacher.pt",
                epochs=1,
                batch_size=4,
                base_channels=8,
                limit=4,
                device_name="cpu",
            )
            history = train_response(
                root / "data",
                root / "teacher.pt",
                root / "response.pt",
                epochs=1,
                batch_size=4,
                base_channels=8,
                train_limit=4,
                development_count=2,
                steps=2,
                intervention_time=0.5,
                guidance_strength=0,
                device_name="cpu",
            )

            model, metadata = load_response(root / "response.pt", torch.device("cpu"))
            output = model(torch.randn(2, 2, 32, 32), torch.full((2,), 0.5))
            self.assertEqual(output.shape, (2, 1, 32, 32))
            self.assertEqual(len(history), 1)
            self.assertEqual(metadata["best_epoch"], 1)
            self.assertEqual(metadata["fitted_scalar"], 0.0)
