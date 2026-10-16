import unittest
import torch
from guidance_benchmark.disk.data import render_disk
from guidance_benchmark.disk.guidance import position_loss, soft_centroid
import json
import tempfile
from pathlib import Path
from guidance_benchmark.core.io import file_sha256
from guidance_benchmark.disk.control import (
    controlled_endpoint,
    roll_each,
    slide_shift_pixels,
    window_boundaries,
)
from guidance_benchmark.disk.data import save_benchmark
from guidance_benchmark.disk.teacher import (
    load_teacher,
    teacher_intervention_endpoint,
    train_teacher,
)


class SoftCentroidTests(unittest.TestCase):
    def test_rendered_disk_centroid_matches_center(self):
        image = torch.from_numpy(render_disk(0.3, 0.6, 4.0))[None, None]
        torch.testing.assert_close(
            soft_centroid(image), torch.tensor([[0.3, 0.6]]), atol=0.01, rtol=0
        )

    def test_position_loss_is_squared_centroid_distance(self):
        image = torch.from_numpy(render_disk(0.3, 0.6, 4.0))[None, None]
        target = torch.tensor([[0.5, 0.5]])
        expected = ((soft_centroid(image) - target) ** 2).sum()
        torch.testing.assert_close(position_loss(image, target), expected)


def tiny_teacher(root: Path) -> dict[str, Path]:
    """Train a one-epoch 8-channel CPU teacher on a 4-image benchmark."""
    data = root / "data"
    save_benchmark(data, sizes={"train": 4, "validation": 4, "test": 4})
    checkpoint = root / "teacher.pt"
    train_teacher(
        data,
        checkpoint,
        epochs=1,
        batch_size=4,
        base_channels=8,
        limit=4,
        device_name="cpu",
    )
    report = root / "teacher.json"
    report.write_text(json.dumps({"checkpoint_sha256": file_sha256(checkpoint)}) + "\n")
    spec = root / "spec.md"
    spec.write_text("registered test protocol\n")
    return {
        "data": data,
        "checkpoint": checkpoint,
        "teacher_report": report,
        "spec": spec,
    }


class WindowAndSlideTests(unittest.TestCase):
    def test_registered_windows_at_fifty_steps(self):
        self.assertEqual(window_boundaries("single", 50), (15,))
        self.assertEqual(window_boundaries("short", 50), tuple(range(13, 18)))
        self.assertEqual(window_boundaries("long", 50), tuple(range(8, 23)))
        self.assertEqual(window_boundaries("all", 50), tuple(range(1, 50)))

    def test_window_without_boundary_or_unknown_name_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "no sampling boundary"):
            window_boundaries("single", 2)
        with self.assertRaisesRegex(ValueError, "unknown window"):
            window_boundaries("middle", 50)

    def test_shift_is_rows_then_columns_and_scales_with_fraction(self):
        centroids = torch.tensor([[0.5, 0.5]])
        targets = torch.tensor([[0.75, 0.25]])
        self.assertEqual(
            slide_shift_pixels(centroids, targets, 1.0).tolist(), [[-8, 8]]
        )
        self.assertEqual(slide_shift_pixels(centroids, targets, 0.0).tolist(), [[0, 0]])

    def test_slide_moves_rendered_disk_to_target(self):
        state = torch.from_numpy(render_disk(0.3, 0.6, 4.0))[None, None]
        target = torch.tensor([[0.6, 0.4]])
        moved = roll_each(state, slide_shift_pixels(soft_centroid(state), target, 1.0))
        torch.testing.assert_close(soft_centroid(moved), target, atol=0.02, rtol=0)


class ControlledEndpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._directory = tempfile.TemporaryDirectory()
        fixture = tiny_teacher(Path(cls._directory.name))
        cls.model, _ = load_teacher(fixture["checkpoint"], torch.device("cpu"))
        cls.targets = torch.tensor([[0.4, 0.6], [0.7, 0.3]], dtype=torch.float32)
        cls.common = {
            "targets": cls.targets,
            "steps": 50,
            "device": torch.device("cpu"),
            "seed": 9,
        }

    @classmethod
    def tearDownClass(cls):
        cls._directory.cleanup()

    def test_single_window_reproduces_e3_intervention_exactly(self):
        e3 = teacher_intervention_endpoint(
            self.model, intervention_time=0.3, guidance_strength=1.0, **self.common
        )
        ours = controlled_endpoint(
            self.model, guidance_steps=(15,), strength_per_step=1.0, **self.common
        )
        torch.testing.assert_close(ours["endpoint"], e3["endpoint"], rtol=0, atol=0)
        torch.testing.assert_close(ours["delta"], e3["delta"], rtol=0, atol=0)

    def test_probes_do_not_change_unguided_endpoint(self):
        plain = controlled_endpoint(self.model, **self.common)
        probed = controlled_endpoint(
            self.model, probe_steps=(5, 10, 15, 25), **self.common
        )
        torch.testing.assert_close(
            probed["endpoint"], plain["endpoint"], rtol=0, atol=0
        )
        self.assertEqual(tuple(probed["probe_centroids"].shape), (2, 4, 2))
        self.assertTrue(torch.isfinite(probed["probe_centroids"]).all())

    def test_zero_fraction_slide_is_unguided_and_slide_conserves_mass(self):
        plain = controlled_endpoint(self.model, **self.common)
        still = controlled_endpoint(
            self.model, slide_step=15, slide_fraction=0.0, **self.common
        )
        torch.testing.assert_close(still["endpoint"], plain["endpoint"], rtol=0, atol=0)
        moved = controlled_endpoint(
            self.model, slide_step=15, slide_fraction=1.0, **self.common
        )
        torch.testing.assert_close(
            moved["delta"].sum(dim=(1, 2)), torch.zeros(2), atol=1e-4, rtol=0
        )

    def test_invalid_control_arguments_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "cannot be combined"):
            controlled_endpoint(
                self.model,
                guidance_steps=(15,),
                strength_per_step=1.0,
                slide_step=15,
                **self.common,
            )
        with self.assertRaisesRegex(ValueError, "interior step"):
            controlled_endpoint(self.model, slide_step=50, **self.common)
        with self.assertRaisesRegex(ValueError, "distinct interior"):
            controlled_endpoint(self.model, probe_steps=(5, 5), **self.common)
