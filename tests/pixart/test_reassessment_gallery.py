"""Saved-only manual review; no real detectors or generators."""

from __future__ import annotations
import importlib
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image


class GalleryTests(unittest.TestCase):
    def fixture(self, base: Path) -> tuple[dict, list[dict]]:
        from guidance_benchmark.pixart import reassessment as m
        from guidance_benchmark.pixart.annotations import digest

        image = base / "fixture.png"
        Image.fromarray(np.zeros((4, 4, 3), np.uint8)).save(image)
        units = [
            dict(
                key=f"{seed}/1/{method}",
                seed=seed,
                image_id=1,
                method=method,
                path=str(image),
                image_sha256=digest(image),
                target=[0.0, 0.0, 4.0, 4.0],
                target_label=7,
                prompt="Original </script><img src=x onerror=alert(1)> prompt",
                original_csr=True,
                original_valid=True,
            )
            for seed in (29, 31, 37)
            for method in m.METHODS
        ]
        quality = {
            name: dict(
                complete=True,
                mse=0.1 if name == "learned" else 0.2,
                clip_ratio=1.0,
                kid_excess=0.0,
            )
            for name in m.METHODS
        }
        inv = dict(
            units=units,
            seeds=[29, 31, 37],
            rows_per_seed=1,
            image_size=4,
            code=m.source_hashes(),
            sources={str(image): digest(image)},
            model_files={},
            original_methods=quality,
            calibration=dict(gain=0.1, kid_allowance=0.01),
            original_status="development_response_failed",
            original_root=str(base / "original"),
        )
        inv["fingerprint"] = m.fingerprint(inv)
        records = [
            dict(
                unit,
                status="completed",
                placement_iou_030=True,
                placement_iou_050=True,
                placement_center=True,
                max_target_iou=1.0,
                detections=dict(boxes=[[0.0, 0.0, 4.0, 4.0]], scores=[0.9], labels=[7]),
            )
            for unit in units
        ]
        return inv, records

    def test_all_methods_targets_original_prompts_and_scores_are_preserved(
        self,
    ) -> None:
        g = importlib.import_module("guidance_benchmark.pixart.reassessment_gallery")
        with tempfile.TemporaryDirectory() as tmp:
            inv, records = self.fixture(Path(tmp))
            cases = g.gallery_cases(inv, records)
            self.assertEqual(len(cases), 3)
            self.assertEqual([c["seed"] for c in cases], [29, 31, 37])
            self.assertEqual(cases[0]["prompt"], inv["units"][0]["prompt"])
            self.assertEqual(cases[0]["target"], [0.0, 0.0, 4.0, 4.0])
            self.assertEqual(
                [r["method"] for r in cases[0]["images"]],
                ["unguided", "scalar", "learned", "oracle"],
            )
            self.assertEqual(
                cases[0]["images"][2]["detections"]["boxes"], [[0.0, 0.0, 4.0, 4.0]]
            )
            page = g.render_html(cases)
            self.assertNotIn("</script><img src=x", page)
            self.assertIn("Official threshold remains IoU", page)
            self.assertIn("≥0.50", page)
            self.assertIn("Diagnostic", page)

    def test_incomplete_or_inconsistent_cases_are_rejected(self) -> None:
        g = importlib.import_module("guidance_benchmark.pixart.reassessment_gallery")
        with tempfile.TemporaryDirectory() as tmp:
            inv, records = self.fixture(Path(tmp))
            with self.assertRaises(ValueError):
                g.gallery_cases(inv, records[:-1])
            records[0] = dict(records[0], target=[0.0, 0.0, 3.0, 3.0])
            with self.assertRaises(ValueError):
                g.gallery_cases(inv, records)

    def test_offline_bundle_contains_every_original_png_and_reuses_verified_output(
        self,
    ) -> None:
        import zipfile
        from guidance_benchmark.pixart import reassessment as m
        from guidance_benchmark.pixart.annotations import digest

        g = importlib.import_module("guidance_benchmark.pixart.reassessment_gallery")
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "scores"
            out = base / "review"
            inv, _ = self.fixture(base)
            m._atomic_json(inv, root / "inventory.json")
            records = m.run_units(
                inv,
                root,
                lambda rgb: dict(
                    boxes=[[0.0, 0.0, 4.0, 4.0]], scores=[0.9], labels=[7]
                ),
            )
            m.write_report(root, m.summarize(inv, records), inv)
            m._atomic_json(
                dict(
                    inventory_sha256=digest(root / "inventory.json"),
                    report_sha256=digest(root / "report.json"),
                ),
                root / "manifest.json",
            )
            with self.assertRaises(ValueError):
                g.build(root, Path(inv["original_root"]))
            result = g.build(root, out)
            self.assertEqual(result["images"], 12)
            self.assertEqual(result["cases"], 3)
            with zipfile.ZipFile(out / "e11-manual-review.zip") as z:
                self.assertEqual(
                    len([n for n in z.namelist() if n.endswith(".png")]), 12
                )
                self.assertIn("index.html", z.namelist())
                self.assertEqual(
                    z.read("images/29-1-learned.png"),
                    Path(inv["units"][0]["path"]).read_bytes(),
                )
            self.assertEqual(g.build(root, out), result)
            score = root / "scores/29/1/learned.json"
            saved = score.read_bytes()
            score.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                g.build(root, out)
            score.write_bytes(saved)
            (out / "images/29-1-learned.png").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                g.build(root, out)
