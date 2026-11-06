"""STUDY1 on CPU: data split, box format, report and bootstrap (no models)."""

from __future__ import annotations
import json
import os
import tempfile
import unittest
from pathlib import Path
import numpy as np

from guidance_benchmark.studies.box_conditioned import data, report
from guidance_benchmark.studies.box_conditioned.gligen import RUNS

REPO = Path(__file__).resolve().parents[2]


def fake_rows(n: int) -> list[dict]:
    return [dict(image_id=i, caption_id=10 * i, prompt=f"p{i}", category="dog", category_id=18, box_xyxy_512=[64.0, 32.0, 256.0, 512.0]) for i in range(n)]


class DataTests(unittest.TestCase):
    def test_study_rows_exclude_closed_ranges(self) -> None:
        rows = fake_rows(1901)
        picked = data.study_rows(rows)
        self.assertEqual(len(picked), 813)
        ids = {r["image_id"] for r in picked}
        for name, span in data.CLOSED.items():
            self.assertFalse(ids & set(span), name)
        self.assertEqual(ids, set(range(1024, 1216)) | set(range(1280, 1901)))

    def test_confirmation_overlap_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "confirmation.jsonl"
            f.write_text(json.dumps(dict(image_id=5)) + "\n")
            with self.assertRaises(ValueError):
                data.check_confirmation(fake_rows(10), f)
            self.assertEqual(data.check_confirmation([dict(image_id=99)], f), 1)

    def test_real_split_when_annotations_present(self) -> None:
        source = REPO / "data" / "coco2017-annotations"
        if not (source / "instances_val2017.json").exists():
            self.skipTest("COCO annotations not available")
        old = Path.cwd()
        try:
            os.chdir(REPO)
            rows = data.eligible()
            picked = data.study_rows(rows)
            data.check_confirmation(picked)
        finally:
            os.chdir(old)
        self.assertEqual((len(rows), len(picked)), (1901, 813))

    def test_box_and_seed(self) -> None:
        row = fake_rows(1)[0]
        self.assertEqual(data.normalized_box(row), [0.125, 0.0625, 0.5, 1.0])
        self.assertNotEqual(data.noise_seed(row, "main"), data.noise_seed(row, "reference"))
        self.assertEqual(data.noise_seed(row), data.noise_seed(dict(row)))
        with self.assertRaises(ValueError):
            data.normalized_box(dict(row, box_xyxy_512=[0, 0, 600, 10]))

    def test_registered_runs(self) -> None:
        self.assertEqual(RUNS["slow"][:4], (False, 50, 7.5, 0.3))
        self.assertEqual(RUNS["fast"][:4], (True, 4, 1.0, 0.3))
        self.assertEqual(RUNS["fast_box_all"][3], 1.0)
        self.assertEqual(RUNS["fast_box_off"][3], 0.0)
        self.assertEqual(RUNS["reference"][4], "reference")
        self.assertEqual(int(0.3 * 4), 1)  # fast reads the box for exactly one step


class ReportTests(unittest.TestCase):
    def write(self, root: Path, run: str, image_id: int, hit: bool, valid: bool = True) -> None:
        d = root / run
        d.mkdir(parents=True, exist_ok=True)
        score = dict(valid=valid, placement_iou_050=hit, placement_iou_030=hit, placement_center=hit, clip=0.3)
        (d / f"{image_id}.json").write_text(json.dumps(dict(row=dict(image_id=image_id), score=score, meta=dict(seconds=0.1))))
        rng = np.random.default_rng(image_id + len(run))
        np.save(d / f"{image_id}.npy", rng.standard_normal(16).astype(np.float32))

    def test_summary_contrasts_and_invalid_counts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(20):
                self.write(root, "slow", i, True)
                self.write(root, "fast", i, i < 5, valid=i != 0)
                self.write(root, "reference", i, False)
            out = report.summarize(root)
        self.assertEqual(out["prompts"], 20)
        self.assertEqual(out["runs"]["slow"]["placement_iou_050"], 1.0)
        self.assertEqual(out["runs"]["fast"]["hits_iou_050"], 4)  # invalid image 0 counts as a miss
        self.assertEqual(out["runs"]["fast"]["invalid"], 1)
        c = out["contrasts"]["fast-vs-slow"]
        self.assertAlmostEqual(c["difference"], -0.8)
        self.assertLess(c["upper95"], 0)
        self.assertIn("kid_vs_reference", out["runs"]["fast"])

    def test_bootstrap_identity(self) -> None:
        x = np.ones(10)
        self.assertEqual(report.bootstrap(x, x), dict(difference=0.0, lower95=0.0, upper95=0.0))


if __name__ == "__main__":
    unittest.main()


class WindowTests(unittest.TestCase):
    def test_windows_on_real_samplers(self) -> None:
        import glob
        from diffusers import LCMScheduler, PNDMScheduler
        from guidance_benchmark.studies.box_conditioned.gligen import window_calls

        cfgs = glob.glob(str(REPO / "hf_cache/hub/models--masterful--gligen-1-4-generation-text-box/snapshots/*/scheduler/scheduler_config.json"))
        if not cfgs:
            self.skipTest("GLIGEN scheduler config not cached")
        pndm = PNDMScheduler.from_config(json.loads(Path(cfgs[0]).read_text()))
        lcm = LCMScheduler.from_config(pndm.config)
        self.assertEqual(window_calls("slow_mid", pndm, 50), set(range(15, 30)))
        self.assertEqual(window_calls("slow_late", pndm, 50), set(range(30, 51)))
        self.assertEqual(window_calls("slow_pixart_window", pndm, 50), set(range(17, 26)))
        self.assertEqual(window_calls("fast_mid", lcm, 4), {1})
        self.assertEqual(window_calls("fast_late", lcm, 4), {2, 3})
        self.assertIsNone(window_calls("slow", pndm, 50))

    def test_box_window_gates_layers_per_call(self) -> None:
        import torch
        from diffusers.models.attention import GatedSelfAttentionDense
        from guidance_benchmark.studies.box_conditioned.gligen import BoxWindow

        class Net(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fuser = GatedSelfAttentionDense(query_dim=8, context_dim=8, n_heads=1, d_head=8)
                self.seen: list[bool] = []

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                self.seen.append(self.fuser.enabled)
                return self.fuser(x, x)

        net = Net()
        window = BoxWindow(net)
        window.arm({1, 3})
        for _ in range(4):
            net(torch.zeros(1, 2, 8))
        self.assertEqual(window.used, [1, 3])
        flags = []
        net.fuser.register_forward_hook(lambda m, a, o: flags.append(m.enabled))
        window.arm({0})
        for _ in range(3):
            net(torch.zeros(1, 2, 8))
        self.assertEqual(flags, [True, False, False])


class FluxTests(unittest.TestCase):
    def test_flux_seeds_boxes_and_runs(self) -> None:
        from guidance_benchmark.studies.box_conditioned import flux_generate as fg

        row = fake_rows(1)[0]
        self.assertEqual(fg.noise_seed(row, "main"), data.noise_seed(row, "main"))
        self.assertEqual(fg.noise_seed(row, "reference"), data.noise_seed(row, "reference"))
        anno = fg.layout_annos(row)[0]
        self.assertEqual(anno["bbox"], [128.0, 64.0, 384.0, 960.0])  # xywh at 1024²
        self.assertEqual(anno["hw"], [1024, 1024])
        self.assertEqual(fg.RUNS["dev"], ("fluxdev", 28, 0.3, "main"))
        self.assertEqual(int(0.3 * fg.RUNS["schnell"][1]), 1)
        self.assertEqual(fg.RUNS["schnell_box_off"][2], 0.0)
        self.assertEqual(int(fg.RUNS["reference"][2] * 28), 0)  # box layers never active
        self.assertEqual(fg.RUNS["reference"][3], "reference")

    def test_generator_is_standalone(self) -> None:
        src = (REPO / "src/guidance_benchmark/studies/box_conditioned/flux_generate.py").read_text()
        self.assertNotIn("from guidance_benchmark", src)
        self.assertNotIn("import guidance_benchmark", src)

    def test_rows_file_matches_study_rows(self) -> None:
        if not (REPO / "data/coco2017-annotations/instances_val2017.json").exists():
            self.skipTest("COCO annotations not available")
        from guidance_benchmark.studies.box_conditioned import score

        old = Path.cwd()
        with tempfile.TemporaryDirectory() as tmp:
            try:
                os.chdir(REPO)
                n = score.write_rows(Path(tmp) / "rows.jsonl", 5)
                rows = [json.loads(l) for l in (Path(tmp) / "rows.jsonl").read_text().splitlines()]
                expected = data.study_rows(data.eligible())[:5]
            finally:
                os.chdir(old)
        self.assertEqual(n, 5)
        self.assertEqual(rows, [json.loads(json.dumps(r, sort_keys=True)) for r in expected])
