"""M3/E28/E29/E30: pool and box rules, targets/reconstruction, PushNet, data loading, decisions (CPU)."""

from __future__ import annotations
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
import numpy as np
import torch
from guidance_benchmark.pixart.response_unet import pushdata, pusheval, pushnet
from guidance_benchmark.pixart.response_unet.run import push_parts, push_root
from tests.pixart.test_wall import report


class PoolTests(unittest.TestCase):
    def test_disjoint_and_boxes(self) -> None:
        rows = [dict(image_id=i, box_xyxy_512=[100, 100, 200, 260]) for i in range(5)]
        pushdata.check_disjoint(rows, {99})
        with self.assertRaises(ValueError):
            pushdata.check_disjoint(rows, {3})
        alt = pushdata.alternative_box(rows[0])
        self.assertIsNotNone(alt)
        self.assertAlmostEqual(alt[2] - alt[0], 100)
        self.assertAlmostEqual(alt[3] - alt[1], 160)
        self.assertLess(pushdata.iou(alt, rows[0]["box_xyxy_512"]), 0.3)
        self.assertTrue(0 <= alt[0] and alt[2] <= 512 and 0 <= alt[1] and alt[3] <= 512)
        self.assertEqual(alt, pushdata.alternative_box(rows[0]))  # deterministic
        self.assertIsNone(pushdata.alternative_box(dict(image_id=1, box_xyxy_512=[0, 0, 500, 500])))  # no room

    def test_nudges_keep_precision(self) -> None:
        v = torch.full((1, 4, 2, 2), 3.3e-6)
        self.assertEqual(pushdata.f32(v).dtype, np.float32)
        self.assertAlmostEqual(float(pushdata.f32(v)[0, 0, 0]), 3.3e-6, places=12)
        self.assertNotAlmostEqual(float(pushdata.f16(v)[0, 0, 0]), 3.3e-6, places=9)  # why fp16 is not used for nudges

    def test_split_and_shards(self) -> None:
        self.assertEqual(sum(pushdata.held_out(i, 4096) for i in range(4096)), 410)
        self.assertFalse(pushdata.held_out(3685, 4096))
        self.assertEqual(sorted(sum((pushdata.shard_indices(12, k) for k in range(6)), [])), list(range(12)))
        self.assertEqual([pushdata.student_replicate(i) for i in range(7)], [0, 1, 2, 0, 1, 2, 0])

    def test_push_parts(self) -> None:
        self.assertEqual(push_parts("m3-pilot"), ("m3", "pilot", -1))
        self.assertEqual(push_parts("m3-shard-4"), ("m3", "full", 4))
        self.assertEqual(push_parts("e29-data-shard-2"), ("e29", "data", 2))
        self.assertEqual(push_parts("e28"), ("e28", "eval", -1))
        self.assertEqual(push_root("e30", 1), Path("results/E30-learned-push-fresh-confirmation/replicate-1"))
        with self.assertRaises(ValueError):
            push_parts("e99")


class TargetTests(unittest.TestCase):
    def test_reconstruction_preserves_size_and_masks(self) -> None:
        from guidance_benchmark.pixart.response_unet.wall import lowpass

        g = torch.Generator().manual_seed(0)
        d = lowpass(torch.randn((2, 4, 64, 64), generator=g), 3.0)  # smooth field, like the σ-blur-tolerant targets
        M = torch.zeros((2, 1, 64, 64))
        M[..., 10:40, 20:50] = 1
        s = pushnet.size_of(d, M)
        delta = pushnet.reconstruct(pushnet.direction_target(d, M), s, M)
        self.assertTrue(torch.allclose(pushnet.size_of(delta, M), s, atol=1e-4))
        self.assertTrue((delta[..., :10, :] == 0).all())
        T = pushnet.direction_target(d, M)
        self.assertTrue(torch.allclose(pushnet.masked_cosine(T, T, torch.nn.functional.avg_pool2d(M, 2)), torch.ones(2), atol=1e-5))
        self.assertGreater(float(pushnet.explained(delta, d, M).min()), 0.5)  # 2× downsampling keeps most energy of a smooth-ish field? random field: still > 0.5 on 2×2 blocks is not guaranteed


class NetTests(unittest.TestCase):
    def synthetic(self, root: Path, prompts: int, kind: dict[str, Any]) -> None:
        (root / "prompts").mkdir(parents=True)
        rng = np.random.default_rng(0)
        for p in range(prompts):
            n = 4
            arrays = {f: rng.normal(size=(n, pushnet.CHANNELS[f], 64, 64)).astype(np.float16) for f in kind["fields"]}
            arrays["M"] = np.ones((n, 1, 64, 64), np.float16)
            arrays["d"] = rng.normal(size=(n, 4, 64, 64)).astype(np.float16)
            arrays.update(energy_guided=np.zeros(n, np.float32), energy_unguided=np.ones(n, np.float32),
                          meta=np.array([[k, b, 0, 0, 0, 1, 1] for k in (0, 1) for b in (0, 1)], np.float64),
                          text=rng.normal(size=(120, 4096)).astype(np.float16), text_mask=np.r_[np.ones(10), np.zeros(110)].astype(np.int8),
                          object_tokens=np.r_[np.ones(2), np.zeros(118)].astype(np.int8), index=np.int64(p))
            pushdata.save_atomic(pushdata.prompt_file(root, p), arrays)

    def test_load_train_fit_predict(self) -> None:
        cfg = dict(lr=1e-3, weight_decay=0.0, batch=4, max_epochs=1, patience=1)
        with tempfile.TemporaryDirectory() as tmp:
            self.synthetic(Path(tmp), 10, pushnet.FIRST)
            data = pushnet.load_examples([Path(tmp)], pushnet.FIRST)
            self.assertEqual(data["d"].shape, (40, 4, 64, 64))
            self.assertEqual(len(pushnet.other_noise_partner(data)), 40)
            tr, ho = pushnet.split(data, 10, 1.0)
            self.assertEqual((len(tr), len(ho)), (36, 4))
            trh, _ = pushnet.split(data, 10, 0.5)
            self.assertTrue(set(trh) < set(tr))
            res = pushnet.train(data, pushnet.FIRST, "none", 1.0, 0, 10, cfg, device="cpu")
            self.assertEqual(len(res["history"]), 1)
            fit = pushnet.fit_check(res["model"], data, pushnet.FIRST, "none", res["scales"], 10, pushnet.fit_alpha(data, tr, pushnet.FIRST), device="cpu")
            self.assertAlmostEqual(fit["zero_explained"]["mean"], 0.0, places=5)
            self.assertEqual(fit["other_noise_cosine"]["n"], 4)
            pushnet.save(Path(tmp) / "m", res, dict(name="m"))
            m, scales, meta = pushnet.load_model(Path(tmp) / "m", pushnet.FIRST, device="cpu")
            inputs = {f: torch.randn((1, pushnet.CHANNELS[f], 64, 64)) for f in pushnet.FIRST["fields"]}
            inputs["M"] = torch.ones((1, 1, 64, 64))
            text = dict(embeddings=torch.randn((1, 120, 4096)), mask=torch.ones((1, 120), dtype=torch.long), tokens=(1, 2))
            delta = pushnet.predict(m, scales, pushnet.FIRST, "both", inputs, text, device="cpu")
            self.assertEqual(tuple(delta.shape), (1, 4, 64, 64))

    def test_variant_zeroes_nudges(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.synthetic(Path(tmp), 2, pushnet.FIRST)
            data = pushnet.load_examples([Path(tmp)], pushnet.FIRST)
            rows = np.arange(4)
            scales = pushnet.channel_scales(data, rows, pushnet.FIRST)
            x = pushnet.assemble(data, rows, pushnet.FIRST, "n899", scales, "cpu")[0]
            # channel order: x674(4) clean(4) nudge899(4) nudge674(4) ...
            self.assertTrue((x[:, 12:16] == 0).all() and not (x[:, 8:12] == 0).all())
            x = pushnet.assemble(data, rows, pushnet.FIRST, "none", scales, "cpu")[0]
            self.assertTrue((x[:, 8:16] == 0).all())


class E31Tests(unittest.TestCase):
    def test_extension_shards(self) -> None:
        all_ext = sorted(sum((pushdata.ext_shard_indices(k) for k in range(12)), []))
        self.assertEqual(all_ext, list(range(4096, 12288)))
        for k in range(12):
            reps = {pushdata.student_replicate(i) for i in pushdata.ext_shard_indices(k)}
            self.assertEqual(reps, {pushdata.ext_shard_replicate(k)})  # one student per job, same rule as M3
        self.assertEqual(push_parts("e31-data-shard-11"), ("e31", "data", 11))
        self.assertEqual(push_root("e31-data-shard-3", 0), pushdata.OUT / "ext-shard-3")
        self.assertEqual(push_parts("e31"), ("e31", "eval", -1))

    def test_fixed_heldout_and_4k_scope(self) -> None:
        data = dict(index=np.array([0, 0, 3700, 3700, 5000, 5000]))
        tr, ho = pushnet.split(data, 12288, 1.0, [3687, 4095])
        self.assertEqual((list(tr), list(ho)), ([0, 1, 4, 5], [2, 3]))
        tr4, _ = pushnet.split(data, 12288, 1.0, [3687, 4095], train_max=4096)
        self.assertEqual(list(tr4), [0, 1])

    def test_big_width_forward(self) -> None:
        m = pushnet.PushNet(19, **pushnet.WIDTHS["big"])
        P, s = m(torch.randn(1, 19, 64, 64), torch.randn(1, 120, 4096), torch.ones(1, 120), torch.randn(1, 4096))
        self.assertEqual((tuple(P.shape), tuple(s.shape)), ((1, 4, 32, 32), (1,)))
        self.assertEqual(len(m.attn), 4)

    def test_decide31(self) -> None:
        cfg = json.loads(Path("experiments/E31-larger-push-network/config.json").read_text())
        cfg["bootstrap_resamples"] = 200
        mk = lambda rates: [DecisionTests.reports(DecisionTests(), pusheval.E31_METHODS, rates) for _ in range(1)][0]
        d = pusheval.decide31(mk({pusheval.M1: 0.5, "net_big_all": 0.9}), cfg, {})
        self.assertEqual(d["outcome"], "success_continue_e29")
        d = pusheval.decide31(mk({pusheval.M1: 0.6, "net_big_all": 0.6}), cfg, {})
        self.assertEqual(d["outcome"], "stop_negative")
        self.assertIn("capacity", d["levers"])


class E32Tests(unittest.TestCase):
    def backend(self) -> Any:
        b = object.__new__(pusheval.PushEvalBackend)
        b.replicate, b.models, b.student, b.text, calls = 1, {}, "TDM", {("p", "c"): {}}, []
        b.calls = calls
        b.noise = lambda seed: torch.zeros((1, 4, 2, 2))
        b.nudge_n = lambda row, x, t, n, eta, count: (calls.append(("nudge", t, n)), x + 1.0)[1]
        b.inputs674 = lambda row, z: (calls.append(("inputs", float(z.mean()))), dict(x674=z.float()))[1]
        b.push_model = lambda root, name, kind: (calls.append(("model", name)), ("NET", {}))[1]
        b.student_step = lambda row, x, t, model, count: (calls.append(("step", t)), x)[1]
        return b

    def test_combo_order(self) -> None:
        orig = pusheval.predict
        pusheval.predict = lambda m, sc, kind, variant, inp, text: torch.full((1, 4, 2, 2), 10.0)
        try:
            b = self.backend()
            x = b.run_combo(dict(prompt="p", category="c"), 0, "combo_late", {})
            self.assertEqual([c for c in b.calls if c[0] != "nudge" or c[1] in (674, 449)][:2], [("inputs", 0.0), ("model", "big_all_s1")])
            self.assertEqual([c[1] for c in b.calls if c[0] == "step"], [674, 449, 224])
            self.assertAlmostEqual(float(x.float().mean()), 12.0)  # push 10 + one late nudge at 674 and 449 each (fake +1)
            b = self.backend()
            b.run_combo(dict(prompt="p", category="c"), 0, "combo_full", {})
            self.assertEqual(b.calls[0][:2], ("nudge", 899))
            self.assertEqual(b.calls[1], ("inputs", 1.0))  # the network sees the M1-nudged start
        finally:
            pusheval.predict = orig

    def test_decide32(self) -> None:
        cfg = json.loads(Path("experiments/E32-network-plus-m1/config.json").read_text())
        cfg["bootstrap_resamples"] = 200
        reps = DecisionTests.reports(DecisionTests(), pusheval.E32_METHODS, {pusheval.M1: 0.5, "combo_late": 0.9, "combo_full": 0.5})
        d = pusheval.decide32(reps, cfg)
        self.assertEqual(d["outcome"], {"combo_late": True, "combo_full": False})


class E33Tests(unittest.TestCase):
    def test_student_files_and_split(self) -> None:
        from guidance_benchmark.pixart.response_unet import outcome
        with tempfile.TemporaryDirectory() as tmp:
            orig = pushdata.OUT
            pushdata.OUT = Path(tmp)
            try:
                for shard, idx in (("shard-0", 0), ("shard-1", 1), ("shard-3", 3700), ("ext-shard-6", 4102), ("ext-shard-1", 4097)):
                    d = Path(tmp) / shard / "prompts"
                    d.mkdir(parents=True, exist_ok=True)
                    np.savez(d / f"{idx:05d}.npz", d=np.zeros((2, 4, 2, 2)))
                files = outcome.student_files(0)
                self.assertEqual(sorted(int(f.stem) for f in files), [0, 3700, 4102])  # shard 0, shard 3, ext-shard 6 → student 0
                tr, ho = outcome.items(files, [3687, 4095])
                self.assertEqual((len(tr), len(ho)), (4, 2))
            finally:
                pushdata.OUT = orig

    def test_scene_term_and_gradient_reaches_network(self) -> None:
        from guidance_benchmark.pixart.response_unet import outcome
        M = torch.zeros((1, 1, 64, 64))
        M[..., :32, :] = 1
        a = torch.ones((1, 4, 64, 64))
        b = a.clone()
        b[..., :32, :] += 5          # change only inside M
        self.assertAlmostEqual(float(outcome.scene_term(b, a, M)), 0.0)
        b[..., 40:, :] += 1          # change outside M
        self.assertGreater(float(outcome.scene_term(b, a, M)), 0.0)
        model = pushnet.PushNet(19)
        ex = dict(x=torch.randn(1, 19, 64, 64), text=torch.randn(1, 120, 4096), tmask=torch.ones(1, 120, dtype=torch.long),
                  obj=torch.randn(1, 4096), x674=torch.randn(1, 4, 64, 64), M=M, d=torch.randn(1, 4, 64, 64))

        class FakePath:
            def run(self, x: torch.Tensor, ex: Any, with_energy: bool) -> Any:
                return x.float() * 2, ([x.float().mean().abs()] if with_energy else [])

        out = outcome.outcome_loss(model, FakePath(), ex, dict(lambda_scene=10.0, lambda_anchor=0.5))
        out["total"].backward()
        self.assertTrue(any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in model.parameters()))
        self.assertEqual(set(out), {"total", "energy", "scene", "teacher"})

    def test_e33_parts(self) -> None:
        self.assertEqual(push_parts("e33-pilot"), ("e33", "pilot", -1))
        self.assertEqual(push_parts("e33-train"), ("e33", "train", -1))
        self.assertEqual(push_root("e33-train", 2), Path("results/E33-outcome-trained-push/train-replicate-2"))


class E34Tests(unittest.TestCase):
    def test_grid_and_names(self) -> None:
        self.assertEqual(len(pusheval.E34_GRID), 16)
        self.assertEqual(len(set(pusheval.E34_GRID)), 16)
        self.assertEqual(pusheval.parse_combo("combo_full_n1_e030_p075"), dict(structure="full", n=1, eta=0.03, scale=0.75, region="none", student="tdm"))
        self.assertEqual(pusheval.parse_combo("combo_late"), dict(structure="late", n=2, eta=0.06, scale=1.0, region="none", student="tdm"))
        self.assertIn(pusheval.combo_name("full", 2, 0.06, 1.0), pusheval.E34_GRID)
        self.assertEqual(push_parts("e34-fresh"), ("e34", "fresh", -1))
        self.assertEqual(push_root("e34-fresh", 1), Path("results/E34-softened-combination/fresh-replicate-1"))

    def test_run_combo_factors(self) -> None:
        b = E32Tests.backend(E32Tests())
        del b.nudge_n  # use the real PushEvalBackend.nudge_n (with constrained_update stubbed below)
        b.grad = lambda row, x, t, model: (None, -torch.ones_like(x))
        orig, origu = pusheval.predict, None
        pusheval.predict = lambda m, sc, kind, variant, inp, text: torch.full((1, 4, 2, 2), 10.0)
        try:
            from guidance_benchmark.pixart.response_unet import wall
            origu = wall.constrained_update
            wall.constrained_update = lambda x, g, eta, variant: x + eta
            count = dict(student_forwards=0, student_backwards=0)
            x = b.run_combo(dict(prompt="p", category="c"), 0, "combo_late_n1_e030_p075", count)
            self.assertAlmostEqual(float(x.float().mean()), 7.5 + 2 * 0.03, places=2)  # scaled push + 1 nudge at 674 and 449 (fp16 latent)
            self.assertEqual(count["student_backwards"], 2)
            count = dict(student_forwards=0, student_backwards=0)
            b.run_combo(dict(prompt="p", category="c"), 0, "combo_full_n2_e060_p100", count)
            self.assertEqual(count["student_backwards"], 6)  # 2 at 899, 674 and 449
        finally:
            pusheval.predict = orig
            if origu:
                wall.constrained_update = origu

    def test_select34(self) -> None:
        cfg = json.loads(Path("experiments/E34-softened-combination/config.json").read_text())
        cfg["bootstrap_resamples"] = 200
        good, better_but_bad = pusheval.combo_name("late", 1, 0.03, 0.75), pusheval.combo_name("full", 2, 0.06, 1.0)
        rates = {m: 0.3 for m in pusheval.E34_GRID}
        rates.update({pusheval.M1: 0.6, good: 0.8, better_but_bad: 0.95})
        reps = DecisionTests.reports(DecisionTests(), pusheval.E34_METHODS, rates)
        for r in reps:
            r["methods"][better_but_bad]["per_seed"][0]["kid_excess"] = 0.02
        d = pusheval.select34(reps, cfg)
        self.assertEqual(d["selected"], good)
        for r in reps:
            for m in pusheval.E34_GRID:
                r["methods"][m]["per_seed"][0]["kid_excess"] = 0.02
        self.assertIsNone(pusheval.select34(reps, cfg)["selected"])


class E35Tests(unittest.TestCase):
    def test_grid_names_and_stages(self) -> None:
        from guidance_benchmark.pixart.response_unet.run import confirm_rows

        self.assertEqual(len(pusheval.E35_GRID), 12)
        self.assertEqual(len(set(pusheval.E35_GRID)), 12)
        self.assertIn("combo_late_n2_e030_p100", pusheval.E35_GRID)  # the E34 configuration, re-generated
        self.assertEqual(pusheval.parse_combo("combo_full_n2_e030_p075_rboth")["region"], "both")
        with self.assertRaises(ValueError):
            pusheval.parse_combo("combo_late_n2_e030_p100_rblur")
        self.assertEqual(push_parts("e35"), ("e35", "fresh", -1))
        self.assertEqual(push_parts("e35-confirm"), ("e35", "confirm", -1))
        self.assertEqual(push_root("e35-confirm", 2), Path("results/E35-background-protected-combination/confirm-replicate-2"))
        study = [dict(image_id=i) for i in range(600)]
        self.assertEqual([r["image_id"] for r in confirm_rows(study, 256, 256)], list(range(256, 512)))
        with self.assertRaises(ValueError):
            confirm_rows(study, 256, 400)  # not enough new rows
        dup = study[:256] + [dict(image_id=3)] + study[257:]
        with self.assertRaises(ValueError):
            confirm_rows(dup, 256, 256)

    def region_backend(self) -> Any:
        b = E32Tests.backend(E32Tests())
        M = torch.zeros((1, 1, 2, 2))
        M[..., 0] = 1.0  # left column is the edit region
        b.inputs674 = lambda row, z: dict(x674=z.float(), M=M)
        return b

    def combo(self, method: str) -> Any:
        orig = pusheval.predict
        pusheval.predict = lambda m, sc, kind, variant, inp, text: torch.full((1, 4, 2, 2), 10.0)
        try:
            return self.region_backend().run_combo(dict(prompt="p", category="c"), 0, method, dict(student_forwards=0, student_backwards=0))
        finally:
            pusheval.predict = orig

    def test_region_mechanics(self) -> None:
        # fake nudge = +1 per call, 2 calls (674, 449); identity student steps; plain path = zeros
        x = self.combo("combo_late_n2_e030_p100")
        self.assertEqual((float(x[..., 0].mean()), float(x[..., 1].mean())), (12.0, 12.0))
        x = self.combo("combo_late_n2_e030_p100_rmask")
        self.assertEqual((float(x[..., 0].mean()), float(x[..., 1].mean())), (12.0, 10.0))  # nudges only inside M
        x = self.combo("combo_late_n2_e030_p100_ranchor")
        self.assertEqual((float(x[..., 0].mean()), float(x[..., 1].mean())), (12.0, 0.0))  # background = plain path
        x = self.combo("combo_full_n2_e030_p075_rboth")
        self.assertEqual(float(x[..., 1].abs().max()), 0.0)

    def cfg(self) -> dict[str, Any]:
        cfg = json.loads(Path("experiments/E35-background-protected-combination/config.json").read_text())
        cfg["bootstrap_resamples"] = 200
        return cfg

    def test_select35_margins(self) -> None:
        grid = pusheval.E35_GRID
        rates = {m: 0.62 for m in grid}
        best, safe = grid[0], grid[5]
        rates.update({pusheval.M1: 0.6, best: 0.95, safe: 0.85})
        reps = DecisionTests.reports(DecisionTests(), grid, rates)
        e22 = DecisionTests.reports(DecisionTests(), (pusheval.M1,), {pusheval.M1: 0.6})
        for r, e in zip(reps, e22):
            r["row_ids"] = e["row_ids"] = list(range(64))
            r["methods"][best]["per_seed"][0]["masked_kid_excess"] = 0.0068  # under the limit 0.0073 but over the 0.9 margin
        d = pusheval.select35(reps, e22, self.cfg())
        self.assertFalse(d["configs"][best]["eligible"])
        self.assertFalse(d["configs"][grid[1]]["checks"]["beats_m1"])
        self.assertEqual(d["selected"], safe)
        for r in reps:
            r["methods"][safe]["per_seed"][0]["clip"] = 0.955  # under the 0.96 selection minimum
        self.assertEqual(pusheval.select35(reps, e22, self.cfg())["outcome"], "stop_negative_no_eligible_config")
        reps[0]["row_ids"] = list(range(1, 65))
        with self.assertRaises(ValueError):
            pusheval.select35(reps, e22, self.cfg())

    def test_decide35(self) -> None:
        sel = pusheval.E35_GRID[3]
        methods = ("tdm_plain", pusheval.M1, sel)
        reps = DecisionTests.reports(DecisionTests(), methods, {pusheval.M1: 0.6, sel: 0.9, "tdm_plain": 0.2})
        self.assertEqual(pusheval.decide35(reps, sel, self.cfg())["outcome"], "confirmed")
        for r in reps:
            r["methods"][sel]["per_seed"][0]["masked_kid_excess"] = 0.0075
        self.assertEqual(pusheval.decide35(reps, sel, self.cfg())["outcome"], "not_confirmed")


class E36Tests(unittest.TestCase):
    def cfg(self) -> dict[str, Any]:
        return json.loads(Path("experiments/E36-m1-relative-confirmation/config.json").read_text())

    def test_stage_and_rows(self) -> None:
        from guidance_benchmark.pixart.response_unet.run import confirm_rows

        self.assertEqual(push_parts("e36"), ("e36", "confirm", -1))
        self.assertEqual(push_root("e36", 0), Path("results/E36-m1-relative-confirmation/confirm-replicate-0"))
        cfg = self.cfg()
        study = [dict(image_id=i) for i in range(813)]
        self.assertEqual([r["image_id"] for r in confirm_rows(study, cfg["rows_start"], cfg["confirm_rows"])], list(range(512, 768)))
        self.assertEqual(cfg["method"], "combo_full_n2_e030_p075")

    def inputs(self, placement_lo: float, upper: float, valid: bool = True) -> tuple[dict[str, Any], dict[str, Any]]:
        m = self.cfg()["method"]
        summary = {k: dict(pooled_iou_050=0.7, pooled_clip_ratio=0.97, kid_excess=dict(mean=0.004)) for k in ("tdm_plain", pusheval.M1, m)}
        confirm = dict(selected=m, vs_m1=dict(difference=0.1, lower95=placement_lo, upper95=0.2), summary=summary)
        ci = dict(pipeline_valid=valid, masked_kid={m: dict(vs_m1=dict(difference=0.0, lower95=-0.002, upper95=upper))},
                  kid={m: dict(vs_m1=dict(difference=0.0, lower95=-0.001, upper95=0.001))})
        return confirm, ci

    def test_decide36(self) -> None:
        cfg = self.cfg()
        self.assertEqual(pusheval.decide36(*self.inputs(0.05, 0.0019), cfg)["outcome"], "confirmed")
        d = pusheval.decide36(*self.inputs(0.05, 0.0021), cfg)
        self.assertEqual((d["outcome"], d["checks"]["background"]), ("not_confirmed", False))
        self.assertEqual(pusheval.decide36(*self.inputs(-0.01, 0.001), cfg)["outcome"], "not_confirmed")
        self.assertEqual(pusheval.decide36(*self.inputs(0.05, 0.001, valid=False), cfg)["outcome"], "invalid")
        confirm, ci = self.inputs(0.05, 0.001)
        confirm["summary"][cfg["method"]]["kid_excess"]["mean"] = 0.0069
        self.assertEqual(pusheval.decide36(confirm, ci, cfg)["checks"]["kid"], False)


class E37Tests(unittest.TestCase):
    def test_stage_rows_and_rule(self) -> None:
        from guidance_benchmark.pixart.response_unet.run import closed_rows

        self.assertEqual(push_parts("e37"), ("e37", "confirm", -1))
        self.assertEqual(push_root("e37", 2), Path("results/E37-closed-set-confirmation/confirm-replicate-2"))
        c36 = json.loads(Path("experiments/E36-m1-relative-confirmation/config.json").read_text())
        c37 = json.loads(Path("experiments/E37-closed-set-confirmation/config.json").read_text())
        for k in ("method", "clip_ratio_minimum", "kid_allowance", "masked_kid_noninferiority_margin", "bootstrap_resamples", "bootstrap_seed"):
            self.assertEqual(c36[k], c37[k], k)  # the E36 rule, unchanged
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "c.jsonl"
            p.write_text("\n".join(json.dumps(dict(image_id=i)) for i in (5, 6, 7)))
            self.assertEqual([r["image_id"] for r in closed_rows(p, [dict(image_id=1)], 3)], [5, 6, 7])
            with self.assertRaises(ValueError):
                closed_rows(p, [dict(image_id=6)], 3)  # overlaps a STUDY1 row
            with self.assertRaises(ValueError):
                closed_rows(p, [], 4)  # wrong count


class E38Tests(unittest.TestCase):
    def cfg(self) -> dict[str, Any]:
        cfg = json.loads(Path("experiments/E38-clean-background-large-confirmation/config.json").read_text())
        cfg["bootstrap_resamples"] = 200
        return cfg

    def test_parts_and_rows(self) -> None:
        from guidance_benchmark.pixart.response_unet.run import e38_confirm_rows

        self.assertEqual(push_parts("e38-tune-D"), ("e38", "tune", 2))
        self.assertEqual(push_parts("e38-confirm-3"), ("e38", "confirm38", 3))
        with self.assertRaises(ValueError):
            push_parts("e38-tune-A")  # set A is reused from E35, never regenerated
        self.assertEqual(push_root("e38-tune-B", 0), Path("results/E38-clean-background-large-confirmation/tune-B-replicate-0"))
        self.assertEqual(push_root("e38-confirm-1", 2), Path("results/E38-clean-background-large-confirmation/confirm-replicate-2/shard-1"))
        cfg = dict(trained_pool=8, confirm_rows=8, confirm_shards=4)
        pool = lambda n: [dict(image_id=i) for i in range(n)]
        self.assertEqual([r["image_id"] for r in e38_confirm_rows(pool, cfg, 1)], [10, 11])
        unstable = lambda n: [dict(image_id=i + (n == 8)) for i in range(n)]
        with self.assertRaises(ValueError):
            e38_confirm_rows(unstable, cfg, 0)

    def sets(self, rates: dict[str, float], masked: dict[str, float], m1_masked: float = 0.0064) -> list[dict[str, Any]]:
        out = []
        for name in "ABCD":
            reps = DecisionTests.reports(DecisionTests(), (pusheval.M1, *pusheval.E38_CANDIDATES), rates)
            for r in reps:
                r["row_ids"] = list(range(64))
                for m in pusheval.E38_CANDIDATES:
                    r["methods"][m]["per_seed"][0]["masked_kid_excess"] = masked.get(m, 0.0064)
            out.append(dict(name=name, reports={m: reps for m in pusheval.E38_CANDIDATES}, m1_reports=reps, m1_masked=m1_masked))
        return out

    def test_select38(self) -> None:
        c = pusheval.E38_CANDIDATES
        rates = {pusheval.M1: 0.6, c[0]: 0.95, c[1]: 0.85, c[2]: 0.72, c[3]: 0.9, c[4]: 0.45}
        masked = {c[0]: 0.0065, c[1]: 0.0058, c[2]: 0.0057, c[3]: 0.0062, c[4]: 0.0050}
        d = pusheval.select38(self.sets(rates, masked), self.cfg())
        self.assertFalse(d["candidates"][c[0]]["eligible"])  # best IoU but dirtier than M1
        self.assertFalse(d["candidates"][c[3]]["clearly_cleaner"])  # cleaner by only 0.0002
        self.assertFalse(d["candidates"][c[4]]["checks"]["beats_m1"])
        self.assertEqual((d["selected"], d["via"]), (c[1], "clearly_cleaner"))
        masked = {c[0]: 0.0065, c[1]: 0.0063, c[2]: 0.0062, c[3]: 0.0063, c[4]: 0.0050}
        d = pusheval.select38(self.sets(rates, masked), self.cfg())
        self.assertEqual((d["selected"], d["via"]), (c[2], "lowest_delta_mask"))  # c4 cleanest but does not beat M1
        bad = self.sets(rates, masked)
        bad[2]["reports"][c[1]] = DecisionTests.reports(DecisionTests(), (c[1],), rates)
        for r in bad[2]["reports"][c[1]]:
            r["row_ids"] = list(range(1, 65))
        with self.assertRaises(ValueError):
            pusheval.select38(bad, self.cfg())

    def test_decide38(self) -> None:
        sel = pusheval.E38_CANDIDATES[1]
        cfg = self.cfg()
        shards = [DecisionTests.reports(DecisionTests(), ("tdm_plain", pusheval.M1, sel), {pusheval.M1: 0.6, sel: 0.85}) for _ in range(4)]
        ci = dict(pipeline_valid=True, kid={sel: dict(point=0.004)}, masked_kid={sel: dict(point=0.006, vs_m1=dict(difference=-0.001, lower95=-0.002, upper95=0.0005))})
        d = pusheval.decide38(shards, ci, sel, cfg)
        self.assertEqual(d["outcome"], "confirmed")
        ci["masked_kid"][sel]["vs_m1"]["upper95"] = 0.0021
        self.assertEqual(pusheval.decide38(shards, ci, sel, cfg)["outcome"], "not_confirmed")
        self.assertEqual(pusheval.decide38(shards[:3], ci, sel, cfg)["outcome"], "incomplete")
        ci["pipeline_valid"] = False
        self.assertEqual(pusheval.decide38(shards, ci, sel, cfg)["outcome"], "invalid")


class E39Tests(unittest.TestCase):
    def cfg(self) -> dict[str, Any]:
        cfg = json.loads(Path("experiments/E39-completeness-checks/config.json").read_text())
        cfg["bootstrap_resamples"] = 200
        return cfg

    def test_names_parts_and_routing(self) -> None:
        from guidance_benchmark.pixart.response_unet import fresh, wall

        self.assertEqual(pusheval.parse_combo(pusheval.E39_METHOD + "_sgad")["student"], "gad")
        self.assertEqual(pusheval.parse_combo(pusheval.E39_METHOD)["student"], "tdm")
        self.assertEqual(pusheval.parse_combo("combo_full_n0_e030_p075")["n"], 0)
        self.assertEqual(len(set(pusheval.E39A_METHODS)), 13)
        for v in pusheval.E39_LADDER[1:]:
            self.assertEqual(fresh.parse(v)["family"], "m1")
        self.assertEqual(fresh.parse("tdm_m2_lr020_k10")["family"], "m2")
        for m in ("b_dsg_g010", "gad_plain", "gad_m1_e060"):
            wall.parse(m)
        self.assertEqual(push_parts("e39-a-3"), ("e39", "part_a", 3))
        self.assertEqual(push_parts("e39-b-1"), ("e39", "part_b", 1))
        with self.assertRaises(ValueError):
            push_parts("e39-b-2")
        self.assertEqual(push_root("e39-a-0", 2), Path("results/E39-completeness-checks/part-a/confirm-replicate-2/shard-0"))
        b = object.__new__(pusheval.PushEvalBackend)
        seen = []
        b.generate_e23 = lambda row, seed, m: seen.append(("e23", m)) or (None, {})
        b.generate_e22 = lambda row, seed, m, c, p, r, kmax, ks: seen.append(("e22", m, kmax, ks)) or (None, {})
        b.text = {("p", "c"): {"tokens": (1,)}}
        for m in ("b_dsg_g010", "gad_m1_e060", pusheval.E39_LADDER[2], "tdm_m2_lr020_k10"):
            b.generate_push(dict(prompt="p", category="c"), 0, m)
        self.assertEqual([x[0] for x in seen], ["e23", "e23", "e22", "e22"])
        self.assertEqual(seen[3][3], [10])

    def test_gad_switch_restores_student(self) -> None:
        b = object.__new__(pusheval.PushEvalBackend)
        b.student, b.gad, used = "TDM", "GAD", []
        b._run_combo = lambda row, seed, method, count: used.append(b.student) or (_ for _ in ()).throw(RuntimeError("boom"))
        with self.assertRaises(RuntimeError):
            b.run_combo({}, 0, pusheval.E39_METHOD + "_sgad", {})
        self.assertEqual((used, b.student), (["GAD"], "TDM"))

    def test_val_rows(self) -> None:
        import hashlib
        from guidance_benchmark.pixart.response_unet.run import e39_val_rows

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "train.jsonl"
            p.write_text("\n".join(json.dumps(dict(image_id=10**9 + i)) for i in range(4)))
            cfg = dict(b_rows_file=str(p), b_rows_md5=hashlib.md5(p.read_bytes()).hexdigest(), b_rows=4, b_shards=2)
            self.assertEqual([r["image_id"] for r in e39_val_rows(cfg, [], [], 1)], [10**9 + 2, 10**9 + 3])
            with self.assertRaises(ValueError):
                e39_val_rows(cfg, [dict(image_id=10**9)], [], 0)  # overlaps STUDY1
            with self.assertRaises(ValueError):
                e39_val_rows(dict(cfg, b_rows_md5="0"), [], [], 0)

    def test_decide39a(self) -> None:
        me = pusheval.E39_METHOD
        rates = {m: 0.5 for m in pusheval.E39A_METHODS}
        rates.update({me: 0.9, pusheval.M1: 0.6, pusheval.E39_ABLATIONS[2]: 0.88, pusheval.E39_GAD[2]: 0.85, "gad_m1_e060": 0.6})
        shards = [DecisionTests.reports(DecisionTests(), pusheval.E39A_METHODS, rates) for _ in range(4)]
        secs = {pusheval.M1: 0.48, pusheval.E39_LADDER[1]: 0.66, pusheval.E39_LADDER[2]: 0.84, me: 0.65}
        for sh in shards:
            for r in sh:
                for m, v in secs.items():
                    r["methods"][m]["per_seed"][0]["generation_seconds_mean"] = v
        ci = dict(pipeline_valid=True, kid={me: dict(point=0.004)}, masked_kid={me: dict(point=0.005, vs_m1=dict(difference=-0.001, lower95=-0.002, upper95=0.0))})
        d = pusheval.decide39a(shards, ci, self.cfg())
        self.assertEqual(d["item1"]["slower_variants"], list(pusheval.E39_LADDER[1:]))
        self.assertEqual(d["outcome"], "matched_latency_confirmed")
        self.assertTrue(d["item2"][pusheval.E39_ABLATIONS[0]]["ablation_supported"])
        self.assertFalse(d["item2"][pusheval.E39_ABLATIONS[2]]["ablation_supported"])  # 0.88 vs 0.9: not separable
        self.assertTrue(d["item3"]["gad"]["transfers_to_gad"])
        for sh in shards:
            for r in sh:
                r["methods"][me]["per_seed"][0]["generation_seconds_mean"] = 0.9
        self.assertEqual(pusheval.decide39a(shards, ci, self.cfg())["outcome"], "matched_latency_not_reached")


class E40Tests(unittest.TestCase):
    def cfg(self) -> dict[str, Any]:
        cfg = json.loads(Path("experiments/E40-matched-latency-quality/config.json").read_text())
        cfg["bootstrap_resamples"] = 200
        return cfg

    def setup(self, rates: dict[str, float], secs: dict[str, float], bad: tuple[str, ...]) -> tuple[list[Any], dict[str, Any]]:
        me = pusheval.E39_METHOD
        shards = [DecisionTests.reports(DecisionTests(), pusheval.E40_METHODS, rates) for _ in range(3)]
        for sh in shards:
            for r in sh:
                for m, v in secs.items():
                    r["methods"][m]["per_seed"][0]["generation_seconds_mean"] = v
        kid = {m: dict(point=0.02 if m in bad else 0.004) for m in pusheval.E40_METHODS}
        masked = {m: dict(point=0.03 if m in bad else 0.006) for m in pusheval.E40_METHODS}
        masked[me]["vs_m1"] = dict(difference=-0.001, lower95=-0.002, upper95=0.0)
        return shards, dict(pipeline_valid=True, kid=kid, masked_kid=masked)

    def test_parts_and_names(self) -> None:
        from guidance_benchmark.pixart.response_unet import fresh

        self.assertEqual(push_parts("e40-2"), ("e40", "ladder", 2))
        with self.assertRaises(ValueError):
            push_parts("e40-3")
        self.assertEqual(push_root("e40-1", 0), Path("results/E40-matched-latency-quality/confirm-replicate-0/shard-1"))
        for v in pusheval.E40_LADDER[1:]:
            self.assertEqual(fresh.parse(v)["family"], "m1")
        self.assertEqual(len(set(pusheval.E40_METHODS)), 8)

    def test_decide40(self) -> None:
        L = pusheval.E40_LADDER
        me = pusheval.E39_METHOD
        rates = {m: 0.6 for m in pusheval.E40_METHODS}
        rates.update({me: 0.9, L[5]: 0.92, L[4]: 0.7, L[3]: 0.65})
        secs = {L[0]: 0.48, L[1]: 0.65, L[2]: 0.65, L[3]: 0.83, L[4]: 0.83, L[5]: 0.83, me: 0.64}
        shards, ci = self.setup(rates, secs, bad=(L[2], L[5]))  # the strongest variant fails quality
        d = pusheval.decide40(shards, ci, self.cfg())
        self.assertEqual(d["competitors"], [L[1], L[3], L[4]])
        self.assertEqual(d["outcome"], "confirmed")
        rates[L[4]] = 0.9  # a quality-passing slower variant ties the method
        shards, ci = self.setup(rates, secs, bad=(L[2], L[5]))
        self.assertEqual(pusheval.decide40(shards, ci, self.cfg())["outcome"], "not_confirmed")
        shards, ci = self.setup(rates, secs, bad=tuple(L))
        d = pusheval.decide40(shards, ci, self.cfg())
        self.assertEqual((d["outcome"], d["competitors"]), ("confirmed", []))
        self.assertIsNotNone(d["note"])
        ci["pipeline_valid"] = False
        self.assertEqual(pusheval.decide40(shards, ci, self.cfg())["outcome"], "invalid")


class E41Tests(unittest.TestCase):
    def backend(self) -> Any:
        from types import SimpleNamespace

        b = object.__new__(pusheval.PushEvalBackend)
        calls: dict[str, list[int]] = dict(nudge=[], att=[])
        sched = SimpleNamespace(alphas_cumprod=torch.linspace(0.9999, 0.0001, 1000).flip(0).clamp(1e-4, 0.9999),
                                add_noise=lambda c, e, t: c + 0.1 * e)

        def objective(v: torch.Tensor, t: int) -> torch.Tensor:
            calls["nudge"].append(t)
            return (v.float() ** 2).mean()

        b.functions = lambda row: (lambda x, t: torch.zeros_like(x), objective, None, None)
        b.noise = lambda seed: torch.ones((1, 4, 64, 64), dtype=torch.float32)
        b.scheduler = sched
        b.attention_map = lambda row, x: (calls["att"].append(1), np.ones((64, 64), np.float32))[1]
        b.calls = calls
        return b

    def test_matched_guidance_schedule(self) -> None:
        b = self.backend()
        count = dict(student_forwards=0, student_backwards=0, teacher_forwards=0)
        out = b.run_teacher_matched(dict(prompt="p", category="c", box_xyxy_512=[0.0, 0.0, 128.0, 128.0]), 0, count)
        from collections import Counter
        self.assertEqual(Counter(b.calls["nudge"]), Counter({899: 3, 854: 1, 809: 1, 764: 1, 719: 1, 674: 2, 449: 2}))
        self.assertEqual(len(b.calls["att"]), 1)  # edit region computed once, at 674
        self.assertEqual(count["teacher_backwards"], 11)
        self.assertEqual(count["teacher_forwards"], 11 + 2 * 20)
        self.assertEqual(tuple(out.shape), (1, 4, 64, 64))
        self.assertAlmostEqual(pusheval.MATCHED_PUSH_ETA, 0.045)

    def test_parts_and_reading(self) -> None:
        self.assertEqual(push_parts("e41-3"), ("e41", "matched", 3))
        self.assertEqual(push_root("e41-0", 1), Path("results/E41-matched-teacher/confirm-replicate-1/shard-0"))
        cfg = json.loads(Path("experiments/E41-matched-teacher/config.json").read_text())
        cfg["bootstrap_resamples"] = 200
        tm, me = pusheval.TEACHER_MATCHED, pusheval.E39_METHOD

        def group(m: str, rate: float) -> list[list[dict[str, Any]]]:
            out = []
            for _ in range(4):
                sh = DecisionTests.reports(DecisionTests(), (m,), {m: rate})
                for r in sh:
                    r["row_ids"] = list(range(64))
                out.append(sh)
            return out

        self.assertEqual(pusheval.decide41(group(tm, 0.95), group(me, 0.6), cfg)["outcome"], "teacher_better")
        self.assertEqual(pusheval.decide41(group(tm, 0.4), group(me, 0.9), cfg)["outcome"], "student_exceeds")
        d = pusheval.decide41(group(tm, 0.6), group(me, 0.6), cfg)
        self.assertEqual(d["outcome"], "student_matches")
        self.assertIn("seconds", d["teacher_matched"])


class E42Tests(unittest.TestCase):
    def test_fenced_schedule(self) -> None:
        b = E41Tests.backend(E41Tests())
        count = dict(student_forwards=0, student_backwards=0, teacher_forwards=0)
        b.run_teacher_matched(dict(prompt="p", category="c", box_xyxy_512=[0.0, 0.0, 128.0, 128.0]), 0, count, fence_all=True)
        from collections import Counter
        self.assertEqual(Counter(b.calls["nudge"]), Counter({899: 3, 854: 1, 809: 1, 764: 1, 719: 1, 674: 2, 449: 2}))  # same guidance as E41
        self.assertEqual(len(b.calls["att"]), 1)  # region drawn once, from the pre-pass
        self.assertEqual(count["teacher_forwards"], 11 + 2 * 20 + 2 * 5)  # E41 plus the 5-step unguided pre-pass
        self.assertEqual(push_parts("e42-2"), ("e42", "matched", 2))
        self.assertEqual(push_root("e42-1", 0), Path("results/E42-fenced-teacher/confirm-replicate-0/shard-1"))


class E44Tests(unittest.TestCase):
    def test_early_variant(self) -> None:
        self.assertEqual(pusheval.parse_combo(pusheval.E44_VARIANT), dict(structure="early", n=2, eta=0.03, scale=0.75, region="none", student="tdm"))
        b = E32Tests.backend(E32Tests())
        del b.nudge_n
        b.grad = lambda row, x, t, model: (None, -torch.ones_like(x))
        orig, origu = pusheval.predict, None
        pusheval.predict = lambda m, sc, kind, variant, inp, text: torch.full((1, 4, 2, 2), 10.0)
        try:
            from guidance_benchmark.pixart.response_unet import wall
            origu = wall.constrained_update
            wall.constrained_update = lambda x, g, eta, variant: x + eta
            count = dict(student_forwards=0, student_backwards=0)
            x = b.run_combo(dict(prompt="p", category="c"), 0, pusheval.E44_VARIANT, count)
            self.assertEqual(count["student_backwards"], 2)  # only the 2 nudges at 899
            self.assertAlmostEqual(float(x.float().mean()), 7.5 + 2 * 0.03, places=2)  # 899 nudges carried into x674 + scaled push; no later nudges
        finally:
            pusheval.predict = orig
            if origu:
                wall.constrained_update = origu
        self.assertEqual(push_parts("e44-1"), ("e44", "matched", 1))
        self.assertEqual(push_root("e44-2", 0), Path("results/E44-early-nudges-push-only/confirm-replicate-0/shard-2"))


class E43Tests(unittest.TestCase):
    def test_anchored_schedule(self) -> None:
        b = E41Tests.backend(E41Tests())
        count = dict(student_forwards=0, student_backwards=0, teacher_forwards=0)
        b.run_teacher_matched(dict(prompt="p", category="c", box_xyxy_512=[0.0, 0.0, 128.0, 128.0]), 0, count, anchor=True)
        from collections import Counter
        self.assertEqual(Counter(b.calls["nudge"]), Counter({899: 3, 854: 1, 809: 1, 764: 1, 719: 1, 674: 2, 449: 2}))  # same guidance as E42
        self.assertEqual(len(b.calls["att"]), 1)
        self.assertEqual(count["teacher_forwards"], 11 + 2 * 20 + 2 * 5 + 2 * 15)  # E42 plus 15 unguided anchor steps (899..269)
        self.assertEqual(push_parts("e43-3"), ("e43", "matched", 3))
        self.assertEqual(push_root("e43-0", 2), Path("results/E43-anchored-teacher/confirm-replicate-2/shard-0"))
class E45Tests(unittest.TestCase):
    def test_parts_roots_and_shards(self) -> None:
        self.assertEqual(push_parts("e45-data-shard-7"), ("e45", "data", 7))
        self.assertEqual(push_root("e45-data-shard-7", 1), Path("results/E45-run-a-push/data/shard-7"))
        shards = [pushdata.e45_shard_indices(12288, k) for k in range(12)]
        self.assertEqual(sorted(i for sh in shards for i in sh), list(range(12288)))  # every prompt exactly once
        self.assertTrue(all(pushdata.ext_shard_replicate(k) == (i % 6) % 3 for k, sh in enumerate(shards) for i in sh))
        cfg = json.loads(Path("experiments/E45-run-a-push/config.json").read_text())
        self.assertEqual((cfg["n_pool"], cfg["data_shards"], cfg["noises"], cfg["heldout_range"]), (12288, 12, [0], [3687, 4095]))

    def test_example449_uses_plain_step1_state_and_window1(self) -> None:
        b = object.__new__(pushdata.PushDataBackend)
        seen: dict[str, Any] = {}
        x674 = torch.full((1, 4, 64, 64), 2.0)
        b.noise = lambda seed: torch.zeros((1, 4, 64, 64))
        b.inputs674 = lambda row, z: dict(x674=x674)
        b.forward = lambda row, x, t, e, model=None: (torch.zeros_like(x), None)
        b.step = lambda x, eps, t: (seen.setdefault("step_from", x.clone()), x + 1)[1]
        b.inputs449 = lambda row, x: dict(x449=x, clean=x, nudge449=x, attention=x[:, :1], box=x[:, :1], M=x[:, :1])
        def pair(row, x, window, key):
            seen["teacher_from"], seen["window"] = x.clone(), window
            return torch.ones((1, 4, 64, 64)), 0.1, 0.2
        b.teacher_pair = pair
        out = b.example449(dict(image_id=1, box_xyxy_512=[0, 0, 1, 1]), 0, pushdata.no_first_push)
        self.assertTrue(torch.equal(seen["teacher_from"].float(), x674))  # teacher starts from the plain student state
        self.assertTrue(torch.equal(seen["step_from"].float(), x674))
        from guidance_benchmark.pixart.response_unet.oracle import WINDOW1
        self.assertEqual(tuple(seen["window"]), WINDOW1)
        self.assertEqual(WINDOW1, (674, 629, 584, 539, 494))  # run A: teacher steps 6-10
        self.assertEqual(set(out), {"x449", "clean", "nudge449", "attention", "box", "M", "d", "energy_guided", "energy_unguided"})
        self.assertEqual(set(pushnet.SECOND["fields"]) - set(out), set())


class E46Tests(unittest.TestCase):
    def teacher(self, anchor: bool) -> tuple[Any, dict[str, int]]:
        b = E41Tests.backend(E41Tests())
        calls = b.calls
        b.attention_map = lambda row, x, t=674: (calls["att"].append(t), np.ones((64, 64), np.float32))[1]
        count = dict(student_forwards=0, student_backwards=0, teacher_forwards=0)
        out = b.run_teacher_runa(dict(prompt="p", category="c", box_xyxy_512=[0.0, 0.0, 128.0, 128.0]), 0, count, anchor=anchor)
        self.assertEqual(tuple(out.shape), (1, 4, 64, 64))
        return b, count

    def test_runa_teacher_schedule(self) -> None:
        from collections import Counter
        b, count = self.teacher(False)
        self.assertEqual(Counter(b.calls["nudge"]), Counter({674: 1, 629: 1, 584: 1, 539: 1, 494: 1, 449: 2}))  # run A + 2 half nudges
        self.assertEqual(b.calls["att"], [449])  # region drawn once, from the look-ahead to 449
        self.assertEqual(count["teacher_forwards"], 2 * 20 + 2 * 5 + 7)
        b, count = self.teacher(True)
        self.assertEqual(count["teacher_forwards"], 2 * 20 + 2 * 5 + 7 + 2 * 10)  # unguided run alongside, steps at 674..269

    def test_runa_student(self) -> None:
        b = object.__new__(pusheval.PushEvalBackend)
        steps: list[int] = []
        M = torch.zeros((1, 1, 64, 64))
        M[..., :32, :] = 1.0
        b.replicate, b.student, b.models = 0, "S", {}
        b.text = {("p", "c"): {}}
        b.noise = lambda seed: torch.zeros((1, 4, 64, 64), dtype=torch.float16)
        b.student_step = lambda row, x, t, model, count: (steps.append(t), x)[1]
        b.inputs449 = lambda row, x: dict(x449=x.float(), M=M)
        b.runa_network = lambda: ("NET", {})
        b.nudge_n = lambda row, x, t, n, eta, count: (steps.append(-t), x + 1)[1]
        orig = pusheval.predict
        pusheval.predict = lambda m, sc, kind, variant, inp, text: torch.full((1, 4, 64, 64), 2.0)
        try:
            x = b.run_runa_student(dict(prompt="p", category="c"), 0, dict(student_forwards=0, student_backwards=0))
        finally:
            pusheval.predict = orig
        self.assertEqual(steps, [899, 674, -449, 449, 224])  # plain steps 1-2, nudges at 449, steps 3-4
        self.assertAlmostEqual(float(x[0, 0, 0, 0]), 0.75 * 2 + 1, places=2)  # push x0.75 + fenced nudge change inside M
        self.assertAlmostEqual(float(x[0, 0, 40, 0]), 0.75 * 2, places=2)  # outside M: push only (push is masked by predict in real use)

    def variant(self, method: str) -> tuple[list[int], torch.Tensor]:
        b = object.__new__(pusheval.PushEvalBackend)
        steps: list[int] = []
        M = torch.zeros((1, 1, 64, 64))
        M[..., :32, :] = 1.0
        b.replicate, b.student, b.models = 0, "S", {}
        b.text = {("p", "c"): {}}
        b.noise = lambda seed: torch.zeros((1, 4, 64, 64), dtype=torch.float16)
        b.student_step = lambda row, x, t, model, count: (steps.append(t), x + 10)[1]
        b.inputs449 = lambda row, x: dict(x449=x.float(), M=M)
        b.runa_network = lambda: ("NET", {})
        b.nudge_n = lambda row, x, t, n, eta, count: (steps.append(-t), x + 1)[1]
        orig = pusheval.predict
        pusheval.predict = lambda m, sc, kind, variant, inp, text: torch.full((1, 4, 64, 64), 2.0)
        try:
            return steps, b.run_push(dict(prompt="p", category="c"), 0, method, dict(student_forwards=0, student_backwards=0))
        finally:
            pusheval.predict = orig

    def test_runa_variants(self) -> None:
        steps, x = self.variant(pusheval.RUNA_NOLATE)
        self.assertEqual(steps, [899, 674, 449, 224])  # no half nudges
        steps, x = self.variant(pusheval.RUNA_ANCHOR)
        self.assertEqual(steps, [899, 674, -449, 449, 449, 224])  # nudges, plain path step at 449, then steps 3 and 4
        # outside M the state equals the plain path after its own step 3 (40) plus step 4 (+10); inside M it keeps the guided change
        self.assertAlmostEqual(float(x[0, 0, 40, 0]), 20 + 10 + 10, places=1)
        self.assertAlmostEqual(float(x[0, 0, 0, 0]), 20 + 1.5 + 1 + 10 + 10, places=1)
        self.assertEqual(push_parts("e47-3"), ("e47", "matched", 3))

    def test_runa_network_rule(self) -> None:
        b = object.__new__(pusheval.PushEvalBackend)
        b.replicate, b.models = 1, {}
        orig = pusheval.load_model
        pusheval.load_model = lambda path, kind: ("NET", {}, dict(fit=dict(net_cosine=dict(mean=0.1), scalar_nudge_cosine=dict(mean=0.2))))
        try:
            from guidance_benchmark.pixart.layout.guidance import AlgorithmFailure
            with self.assertRaises(AlgorithmFailure):
                b.runa_network()
        finally:
            pusheval.load_model = orig
        self.assertEqual(push_parts("e46-2"), ("e46", "matched", 2))
        self.assertEqual(push_root("e46-1", 0), Path("results/E46-run-a-evaluation/confirm-replicate-0/shard-1"))


class E48Tests(unittest.TestCase):
    def test_anchor224_and_late(self) -> None:
        from tests.pixart.test_push import E35Tests
        t = E35Tests()
        b = t.region_backend()
        steps: list[int] = []
        step0 = b.student_step
        b.student_step = lambda row, x, tt, model, count: (steps.append(tt), x + 100)[1]  # every step adds 100
        orig = pusheval.predict
        pusheval.predict = lambda m, sc, kind, variant, inp, text: torch.full((1, 4, 2, 2), 10.0)
        try:
            x = b.run_push(dict(prompt="p", category="c"), 0, pusheval.RUNB_ANCHOR, dict(student_forwards=0, student_backwards=0))
        finally:
            pusheval.predict = orig
            b.student_step = step0
        # outside M (right column) the image equals the plain path: 3 plain steps (899, 674, 449) + the final 224 step
        self.assertAlmostEqual(float(x[..., 1].mean()), 400.0, places=0)
        self.assertIn(449, steps[steps.index(674):])  # the plain path is advanced to 224 before the last step
        self.assertEqual(pusheval.parse_combo(pusheval.RUNB_LATE)["structure"], "late")
        self.assertEqual(push_parts("e48-0"), ("e48", "matched", 0))
        self.assertEqual(push_root("e48-2", 1), Path("results/E48-run-b-completion/confirm-replicate-1/shard-2"))

    def test_runb_box_teacher_uses_window0(self) -> None:
        b = object.__new__(pusheval.PushEvalBackend)
        seen = {}
        from guidance_benchmark.pixart.layout import guidance
        orig = guidance.sample_path
        guidance.sample_path = lambda noise, sch, c, u, obj, times, eta: (seen.update(times=times, eta=eta), (torch.zeros((1, 4, 64, 64)), {}))[1]
        b.functions = lambda row: (None, None, None, None)
        b.noise = lambda seed: torch.zeros((1, 4, 64, 64))
        b.scheduler = None
        try:
            b.run_push(dict(prompt="p", category="c"), 0, pusheval.TEACHER_RUNB_BOX, dict(student_forwards=0, student_backwards=0, teacher_forwards=0))
        finally:
            guidance.sample_path = orig
        self.assertEqual((seen["times"], seen["eta"]), ((899, 854, 809, 764, 719), 0.06))


class E49Tests(unittest.TestCase):
    def run_variant(self, method: str) -> tuple[list[int], Any]:
        from tests.pixart.test_push import E35Tests
        b = E35Tests().region_backend()
        nudges: list[int] = []
        b.nudge_n = lambda row, x, t, n, eta, count: (nudges.append(t), x + 1)[1]
        orig = pusheval.predict
        pusheval.predict = lambda m, sc, kind, variant, inp, text: torch.full((1, 4, 2, 2), 10.0)
        try:
            x = b.run_push(dict(prompt="p", category="c"), 0, method, dict(student_forwards=0, student_backwards=0))
        finally:
            pusheval.predict = orig
        return nudges, x

    def test_nudge_sets(self) -> None:
        self.assertEqual(self.run_variant(pusheval.RUNB_ANCHOR)[0], [899, 674, 449])
        self.assertEqual(self.run_variant(pusheval.RUNB_ANCHOR + "_no674")[0], [899, 449])
        self.assertEqual(self.run_variant(pusheval.RUNB_ANCHOR + "_no449")[0], [899, 674])
        nudges, x = self.run_variant(pusheval.RUNB_ANCHOR + "_nolate")
        self.assertEqual(nudges, [899])
        self.assertEqual(float(x[..., 1].abs().max()), 0.0)  # background still copied from the plain path
        self.assertEqual(push_parts("e49-2"), ("e49", "matched", 2))
class A25Tests(unittest.TestCase):
    def test_noise_check_and_parts(self) -> None:
        import hashlib
        from guidance_benchmark.pixart.response_unet import regions
        b = object.__new__(pusheval.PushEvalBackend)
        b.noise = lambda seed: torch.full((1, 4, 64, 64), float(seed), dtype=torch.float16)
        z = b.noise(5)
        good = dict(noise_seed=5, initial_noise_sha256=hashlib.sha256(z.cpu().numpy().tobytes()).hexdigest())
        self.assertTrue(torch.equal(regions.noise_for(b, good), z))
        with self.assertRaises(ValueError):
            regions.noise_for(b, dict(good, noise_seed=6))
        self.assertEqual(push_parts("a25-3"), ("a25", "matched", 3))


class BackendNameTests(unittest.TestCase):
    def test_push_model_does_not_shadow_teacher(self) -> None:
        """E28 eval job 8754788 called the teacher transformer with a Path: a method named `model` lost to the teacher attribute."""
        b = object.__new__(pusheval.PushEvalBackend)
        b.model, b.models = "TEACHER", {}
        orig = pusheval.load_model
        pusheval.load_model = lambda path, kind, device="cuda": ("NET", {"x": 1.0}, {})
        try:
            self.assertEqual(b.push_model(Path("r"), "n", pushnet.FIRST)[0], "NET")
        finally:
            pusheval.load_model = orig
        self.assertNotIn("model", vars(pusheval.PushEvalBackend))


class RunListTests(unittest.TestCase):
    def test_parse_runs_rejects_commas(self) -> None:
        self.assertEqual(pushnet.parse_runs("a:1.0:0:both+b:0.5:1:none:big:4k"), [("a", "1.0", "0", "both", "base", "all"), ("b", "0.5", "1", "none", "big", "4k")])
        with self.assertRaises(ValueError):
            pushnet.parse_runs("a:1.0:0:both:huge:all")
        with self.assertRaises(ValueError):
            pushnet.parse_runs("a:1.0:0:both,b:0.5:1:none")  # qsub -v would truncate this to the first entry
        with self.assertRaises(ValueError):
            pushnet.parse_runs("a:1.0:0:other")


class DecisionTests(unittest.TestCase):
    def reports(self, methods: tuple[str, ...], rates: dict[str, float]) -> list[dict[str, Any]]:
        out = []
        for _ in range(3):
            r = report(methods, rates)
            for m in methods:
                r["methods"][m]["per_seed"][0].update(masked_kid_excess=0.005, scene_S=0.7)
            out.append(r)
        return out

    def cfg(self) -> dict[str, Any]:
        cfg = json.loads(Path("experiments/E28-first-push-network/config.json").read_text())
        cfg["bootstrap_resamples"] = 200
        return cfg

    def test_decide28(self) -> None:
        base = {pusheval.CTL: 0.3, pusheval.M1: 0.6, "net_q": 0.5, "net_h": 0.6}
        d = pusheval.decide28(self.reports(pusheval.E28_METHODS, {**base, "net_full": 0.8}), self.cfg(), {})
        self.assertEqual(d["outcome"], "continue_to_stage3")
        d = pusheval.decide28(self.reports(pusheval.E28_METHODS, {**base, "net_full": 0.5}), self.cfg(), {})
        self.assertEqual(d["outcome"], "stop_negative")
        flat = self.reports(pusheval.E28_METHODS, base)
        for r in flat:
            same = r["methods"][pusheval.CTL]["per_seed"][0]["per_image_iou"]
            for m in ("net_q", "net_full"):
                r["methods"][m]["per_seed"][0]["per_image_iou"] = list(same)
        d = pusheval.decide28(flat, self.cfg(), {})
        self.assertTrue(d["flat_curve"])

    def test_decide29_and_30(self) -> None:
        cfg = self.cfg()
        orig = pusheval.frozen_first
        pusheval.frozen_first = lambda models=None: "net_full_s1"
        try:
            d = pusheval.decide29(self.reports(pusheval.E29_METHODS, {pusheval.M1: 0.5, "net12": 0.9}), cfg, {})
            self.assertEqual(d["selected"], "net12")
            d = pusheval.decide29(self.reports(pusheval.E29_METHODS, {pusheval.M1: 0.5, "net12": 0.4, "net1": 0.9}), cfg, {})
            self.assertEqual(d["selected"], "net1")
            d = pusheval.decide29(self.reports(pusheval.E29_METHODS, {pusheval.M1: 0.9, "net12": 0.4, "net1": 0.4}), cfg, {})
            self.assertIsNone(d["selected"])
        finally:
            pusheval.frozen_first = orig
        mine = self.reports(("net12",), {"net12": 0.9})
        e22 = self.reports((pusheval.M1,), {pusheval.M1: 0.4})
        for a, b in zip(mine, e22):
            a["row_ids"] = b["row_ids"] = list(range(64))
        self.assertEqual(pusheval.decide30(mine, e22, "net12", cfg)["outcome"], "confirmed")

    def test_frozen_first_uses_heldout_loss_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for s, loss in ((0, 0.5), (1, 0.3), (2, 0.4)):
                (Path(tmp) / f"net_full_s{s}").mkdir()
                (Path(tmp) / f"net_full_s{s}" / "train.json").write_text(json.dumps(dict(best_heldout_loss=loss)))
            self.assertEqual(pusheval.frozen_first(Path(tmp)), "net_full_s1")


if __name__ == "__main__":
    unittest.main()


class A29Tests(unittest.TestCase):
    def test_region_of_stops_at_first_region(self) -> None:
        from guidance_benchmark.pixart.response_unet import regions
        b = object.__new__(pusheval.PushEvalBackend)
        steps: list[str] = []

        def fake_run(row, seed, method, count):
            steps.append("start")
            b._frame("region", "Mark edit region", 674, None, region=torch.full((1, 1, 64, 64), 0.5))
            steps.append("after")  # must not run: generation stops once the region is marked
            return torch.zeros(1)

        b.run_push = fake_run
        m = regions.region_of(b, dict(), 0, "x")
        self.assertEqual(m.shape, (64, 64))
        self.assertEqual(steps, ["start"])
        self.assertIsNone(b.frame_hook)
        b.run_push = lambda row, seed, method, count: torch.zeros(1)
        with self.assertRaises(ValueError):
            regions.region_of(b, dict(), 0, "y")
        self.assertEqual(push_parts("a29-1"), ("a29", "matched", 1))


class E51Tests(unittest.TestCase):
    def backend(self):
        from types import SimpleNamespace
        b = object.__new__(pusheval.PushEvalBackend)
        ac = torch.linspace(0.999, 0.01, 1000)
        sched = SimpleNamespace(alphas_cumprod=ac)
        sched.add_noise = lambda clean, eps, t: ac[t].sqrt().view(-1, 1, 1, 1) * clean + (1 - ac[t]).sqrt().view(-1, 1, 1, 1) * eps
        b.scheduler = sched
        b.noise = lambda seed: torch.ones(1, 4, 8, 8) * 0.5
        objective = lambda v, t: (v * torch.arange(v.numel()).view_as(v)).sum() * 1e-3
        cond = lambda x, t, active: (0.3 * x, None)
        uncond = lambda x, t: 0.1 * x
        b.functions = lambda row: (None, objective, cond, uncond)
        return b

    def count(self):
        return dict(student_forwards=0, student_backwards=0, teacher_forwards=0)

    def test_zero_rate_is_unguided_and_guidance_changes_path(self) -> None:
        b = self.backend()
        w = pusheval.SPHERE_WINDOWS["w1"]
        plain = b.run_teacher_sphere({}, 0, self.count(), w, 0.0)
        off = b.run_teacher_sphere({}, 0, self.count(), (), 0.2)
        self.assertTrue(torch.equal(plain, off))
        guided = b.run_teacher_sphere({}, 0, self.count(), w, 0.2)
        self.assertFalse(torch.allclose(plain, guided))

    def test_renoise_stays_on_sphere(self) -> None:
        from guidance_benchmark.pixart.response_unet.wall import dsg_renoise
        torch.manual_seed(0)
        clean, eps, g = torch.randn(1, 4, 8, 8), torch.randn(1, 4, 8, 8), torch.randn(1, 4, 8, 8)
        a, s = torch.tensor(0.7), torch.tensor(0.6)
        out = dsg_renoise(clean, eps, g, a, s, 0.2)
        self.assertAlmostEqual(float((out - a * clean).norm()), float((s * eps).norm()), places=4)

    def test_names(self) -> None:
        self.assertEqual(len(pusheval.E51_METHODS), 10)
        self.assertEqual(pusheval.sphere_params("teacher_dsg_w01_g005"), (pusheval.SPHERE_WINDOWS["w01"], 0.05))
        with self.assertRaises(ValueError):
            pusheval.sphere_params("teacher_dsg_w2_g010")
        self.assertEqual(push_parts("e51-tune-B"), ("e51", "tune", 0))


class E51StageBTests(unittest.TestCase):
    def test_parts_and_methods(self) -> None:
        self.assertEqual(push_parts("e51-2"), ("e51", "matched", 2))
        self.assertEqual(push_parts("e51-tune-B"), ("e51", "tune", 0))
        for m in pusheval.E51_TEST:
            self.assertIn(m, pusheval.E51_METHODS)
        self.assertEqual(pusheval.sphere_params(pusheval.E51_TEST[0]), (pusheval.SPHERE_WINDOWS["w1"], 0.10))
        self.assertEqual(pusheval.sphere_params(pusheval.E51_TEST[1]), (pusheval.SPHERE_WINDOWS["w0"], 0.05))


class E52E53Tests(unittest.TestCase):
    def test_parts_roots_and_methods(self) -> None:
        from guidance_benchmark.pixart.response_unet import pushdata
        from guidance_benchmark.pixart.response_unet.run import push_root
        self.assertEqual(push_parts("e52-data-shard-3"), ("e52", "data", 3))
        self.assertEqual(push_parts("e53-data-shard-11"), ("e53", "data", 11))
        self.assertEqual(push_parts("e52-2"), ("e52", "matched", 2))
        self.assertEqual(push_root("e53-data-shard-4", 1), pushdata.OUT53 / "shard-4")
        self.assertEqual(len(pusheval.E52_METHODS), 5)
        self.assertTrue(all(m.startswith("sphb_") for m in pusheval.E52_METHODS))
        self.assertTrue(all(m.startswith("spha_") for m in pusheval.E53_METHODS))

    def test_prefix_routes_to_the_same_recipe_with_the_sphere_network(self) -> None:
        b = object.__new__(pusheval.PushEvalBackend)
        seen = []
        orig = pusheval.PushEvalBackend.run_combo
        pusheval.PushEvalBackend.run_combo = lambda self, row, seed, method, count: (seen.append((method, self.sphere_net)), torch.zeros(1))[1]
        try:
            b.run_push({}, 0, "sphb_combo_full_n0_e030_p075", {})
        finally:
            pusheval.PushEvalBackend.run_combo = orig
        self.assertEqual(seen, [("combo_full_n0_e030_p075", "b")])
        self.assertIsNone(b.sphere_net)

    def test_sphere_pair_zero_at_zero_rate_and_cached(self) -> None:
        from types import SimpleNamespace
        from guidance_benchmark.pixart.response_unet import pushdata
        b = object.__new__(pushdata.PushDataBackend)
        ac = torch.linspace(0.999, 0.01, 1000)
        sched = SimpleNamespace(alphas_cumprod=ac)
        sched.add_noise = lambda clean, eps, t: ac[t].sqrt().view(-1, 1, 1, 1) * clean + (1 - ac[t]).sqrt().view(-1, 1, 1, 1) * eps
        b.scheduler = sched
        obj = lambda v, t: (v * torch.arange(v.numel()).view_as(v)).sum() * 1e-3
        b.functions = lambda row: (None, obj, lambda x, t, a: (0.3 * x, None), lambda x, t: 0.1 * x)
        b.extra_cache = {}
        x = torch.ones(1, 4, 8, 8) * 0.5
        w = (899, 854, 809, 764, 719)
        b.sphere_gr = 0.05
        d, eg, eu = b.teacher_pair({}, x, w, ("k",))
        self.assertTrue(torch.isfinite(d).all())
        self.assertGreater(float(d.abs().max()), 0.0)
        self.assertIn(("k",), b.extra_cache)
        u = b.sphere_advance({}, x, w, 0.0)
        self.assertTrue(torch.equal(u, b.sphere_advance({}, x, w, 0.0)))


class A30Tests(unittest.TestCase):
    def test_sphere_teacher_emits_frames_without_changing_output(self) -> None:
        from guidance_benchmark.pixart.response_unet import trace
        b = E51Tests().backend()
        frames = []
        w = pusheval.SPHERE_WINDOWS["w1"]
        plain = b.run_teacher_sphere({}, 0, E51Tests().count(), w, 0.1)
        b.frame_hook = lambda kind, label, t, x, clean, region, model: frames.append((kind, t, model))
        try:
            hooked = b.run_teacher_sphere({}, 0, E51Tests().count(), w, 0.1)
        finally:
            b.frame_hook = None
        self.assertTrue(torch.equal(plain, hooked))
        self.assertEqual(frames[0][0], "before")
        self.assertEqual(sum(1 for f in frames if f[0] == "sphere"), 5)
        self.assertEqual(len(frames), 21)
        self.assertTrue(all(f[2] == "teacher" for f in frames))
        self.assertEqual(push_parts("a30-trace"), ("a30", "trace", -1))
        self.assertEqual(trace.A30_ROWS, (541911, 558436))
        self.assertEqual(len(set(trace.A30_METHODS)), 10)


class E54Tests(unittest.TestCase):
    def backend(self, region: torch.Tensor | None = None):
        b = E51Tests().backend()
        b.frame_hook = None
        b.region_at = lambda row, state, t: torch.ones(1, 1, 8, 8) * 0.5 if region is None else region
        return b

    def count(self):
        return dict(student_forwards=0, student_backwards=0, teacher_forwards=0)

    def test_without_anchor_equals_the_plain_guided_teachers(self) -> None:
        from guidance_benchmark.pixart.layout.guidance import sample_path
        b = self.backend()
        _, obj, cond, uncond = b.functions({})
        for m in ("teacher_runa_box_anchor", "teacher_runb_box_anchor"):
            times, eta, _ = pusheval.E54_ANCHOR[m]
            ref, _ = sample_path(b.noise(0), b.scheduler, cond, uncond, obj, times, eta)
            self.assertTrue(torch.equal(b.run_teacher_plain_anchor({}, 0, self.count(), times, eta=eta, anchor=False), ref))
        for m in ("teacher_dsg_w1_g010_anchor", "teacher_dsg_w0_g005_anchor"):
            times, _, gr = pusheval.E54_ANCHOR[m]
            ref = b.run_teacher_sphere({}, 0, self.count(), times, gr)
            self.assertTrue(torch.equal(b.run_teacher_plain_anchor({}, 0, self.count(), times, gr=gr, anchor=False), ref))

    def test_full_region_changes_nothing_and_empty_region_is_unguided(self) -> None:
        times, eta, _ = pusheval.E54_ANCHOR["teacher_runb_box_anchor"]
        free = self.backend().run_teacher_plain_anchor({}, 0, self.count(), times, eta=eta, anchor=False)
        full = self.backend(torch.ones(1, 1, 8, 8)).run_teacher_plain_anchor({}, 0, self.count(), times, eta=eta)
        self.assertTrue(torch.allclose(full, free))
        unguided = self.backend().run_teacher_plain_anchor({}, 0, self.count(), times, eta=0.0, anchor=False)
        empty = self.backend(torch.zeros(1, 1, 8, 8)).run_teacher_plain_anchor({}, 0, self.count(), times, eta=eta)
        self.assertTrue(torch.allclose(empty, unguided))
        half = self.backend().run_teacher_plain_anchor({}, 0, self.count(), times, eta=eta)
        self.assertFalse(torch.allclose(half, free))

    def test_region_frame_and_look_ahead_level(self) -> None:
        for m, level in (("teacher_runb_box_anchor", 674), ("teacher_runa_box_anchor", 449)):
            b, seen = self.backend(), []
            b.region_at = lambda row, state, t: (seen.append(t), torch.ones(1, 1, 8, 8))[1]
            frames = []
            b.frame_hook = lambda kind, label, t, *a: frames.append(kind)
            times, eta, gr = pusheval.E54_ANCHOR[m]
            b.run_teacher_plain_anchor({}, 0, self.count(), times, eta=eta, gr=gr)
            self.assertEqual(seen, [level])
            self.assertEqual(frames[:2], ["before", "region"])

    def test_dispatch_names_and_parts(self) -> None:
        b = object.__new__(pusheval.PushEvalBackend)
        seen = []
        b.run_teacher_plain_anchor = lambda row, seed, count, times, eta, gr: (seen.append((times, eta, gr)), torch.zeros(1))[1]
        b.run_teacher_runa = lambda row, seed, count, anchor=False, fence=True: (seen.append(("runa", anchor, fence)), torch.zeros(1))[1]
        for m in pusheval.E54_METHODS:
            b.run_push({}, 0, m, {})
        self.assertEqual(seen[:4], list(pusheval.E54_ANCHOR.values()))
        self.assertEqual(seen[4], ("runa", False, False))
        self.assertEqual(push_parts("e54-3"), ("e54", "matched", 3))
        with self.assertRaises(ValueError):
            pusheval.PushEvalBackend.run_teacher_runa(b, {}, 0, {}, anchor=True, fence=False)

    def test_cpu_summaries_know_every_e54_method(self) -> None:
        from guidance_benchmark.pixart import kid_pooled, seams
        self.assertEqual(seams.E54_METHODS, pusheval.E54_METHODS)
        self.assertTrue(all(kid_pooled.STORES[m] == "E54-background-kept-teachers" for m in pusheval.E54_METHODS))

class E55Tests(unittest.TestCase):
    def test_parts_and_dispatch(self) -> None:
        self.assertEqual(push_parts("e55-2"), ("e55", "matched", 2))
        b = object.__new__(pusheval.PushEvalBackend)
        seen = []
        orig = pusheval.PushEvalBackend._run_combo
        pusheval.PushEvalBackend._run_combo = lambda self, row, seed, method, count, anchor224=False, skip=(), copy_at=(674, 449): (seen.append((method, copy_at, anchor224)), torch.zeros(1))[1]
        try:
            b.run_push({}, 0, "combo_full_n2_e030_p075_rboth_c449", {})
        finally:
            pusheval.PushEvalBackend._run_combo = orig
        self.assertEqual(seen, [("combo_full_n2_e030_p075_rboth", (449,), False)])
        self.assertEqual(pusheval.E55_COPY["combo_full_n2_e030_p075_rboth"], (674, 449))

    def test_cpu_summaries_know_e55(self) -> None:
        from guidance_benchmark.pixart import kid_pooled, seams
        self.assertEqual(seams.E55_METHODS, pusheval.E55_METHODS)
        self.assertTrue(all(kid_pooled.STORES[m] == "E55-copy-schedule-check" for m in pusheval.E55_METHODS))
        self.assertEqual(len(kid_pooled.A24_METHODS), 11)  # the A24 default is unchanged


class E59Tests(unittest.TestCase):
    def test_windows_parts_and_dispatch(self) -> None:
        self.assertEqual(pusheval.box_window("teacher_box_s1_5"), (899, 854, 809, 764, 719))  # = run B
        self.assertEqual(pusheval.box_window("teacher_box_s3_7"), (809, 764, 719, 674, 629))
        self.assertEqual(len(pusheval.E59_METHODS), 5)
        self.assertEqual(push_parts("e59-tune-B"), ("e59", "tune", 0))
        b = object.__new__(pusheval.PushEvalBackend)
        seen = []
        b.run_teacher_runb_box = lambda row, seed, count, times=None: (seen.append(times), torch.zeros(1))[1]
        b.run_push({}, 0, "teacher_box_s4_8", {})
        self.assertEqual(seen, [(764, 719, 674, 629, 584)])
        with self.assertRaises(ValueError):
            pusheval.box_window("teacher_box_s0_4")

class E56E58LadderTests(unittest.TestCase):
    def runa_backend(self):
        """Run-A student with stand-in model calls: steps scale the state, nudges add a constant, the push adds ones."""
        b = object.__new__(pusheval.PushEvalBackend)
        b.frame_hook, b.text = None, {("p", "c"): {}}
        b.noise = lambda seed: torch.ones(1, 4, 8, 8)
        b.student = None
        b.calls = []
        b.student_step = lambda row, x, t, st, count: (b.calls.append(("step", t)), (x.float() * 0.9 + 0.01).to(torch.float16))[1]
        b.nudge_n = lambda row, x, t, n, eta, count: (b.calls.append(("nudge", t, n, eta)), (x.float() + eta).to(torch.float16))[1]
        M = torch.zeros(1, 1, 8, 8); M[..., :4] = 1
        b.inputs449 = lambda row, x: dict(x449=x.float(), M=M)
        b.runa_network = lambda: (None, None)
        return b, M

    def go(self, b, **kw):
        orig = pusheval.predict
        pusheval.predict = lambda *a, **k: torch.ones(1, 4, 8, 8)
        try:
            return b.run_runa_student({"prompt": "p", "category": "c"}, 0, dict(student_forwards=0, student_backwards=0), **kw)
        finally:
            pusheval.predict = orig

    def test_defaults_keep_the_e46_recipe(self) -> None:
        b, M = self.runa_backend()
        self.go(b)
        self.assertEqual(b.calls, [("step", 899), ("step", 674), ("nudge", 449, 2, 0.03), ("step", 449), ("step", 224)])

    def test_ladder_options(self) -> None:
        b, M = self.runa_backend()
        self.go(b, **pusheval.E57_ROWS["ladA_6"])
        self.assertEqual(b.calls, [("step", 899), ("nudge", 674, 2, 0.03), ("step", 674), ("nudge", 449, 2, 0.03), ("step", 449),
                                   ("nudge", 224, 2, 0.03), ("step", 224)])
        steps = [c for c in b.calls if c[0] == "nudge"]
        self.assertEqual([c[1] for c in steps], [674, 449, 224])
        b2, _ = self.runa_backend()
        out_push = self.go(b2, **pusheval.E57_ROWS["ladA_3c"])
        b3, _ = self.runa_backend()
        out_none = self.go(b3, **pusheval.E57_ROWS["ladA_2b"])  # no push: differs from the pushed row
        self.assertFalse(torch.allclose(out_push.float(), out_none.float()))

    def test_one_copy_before_step_4_and_plain_path_with_pre_nudges(self) -> None:
        b, M = self.runa_backend()
        out = self.go(b, **pusheval.E57_ROWS["ladA_7_5a"])
        # the plain path is rebuilt from the noise (2 extra steps) and advanced once; outside M the result equals it after step 4
        self.assertEqual([c for c in b.calls if c[0] == "step"].count(("step", 899)), 2)
        b2, _ = self.runa_backend()
        plain = torch.ones(1, 4, 8, 8)
        for _ in range(3):
            plain = (plain * 0.9 + 0.01)
        expect_out = (plain * 0.9 + 0.01)
        self.assertTrue(torch.allclose(out.float()[..., 4:], expect_out[..., 4:], atol=2e-3))

    def test_names_parts_and_dispatch(self) -> None:
        self.assertEqual(len(pusheval.E56_METHODS), 18)
        self.assertEqual(len(pusheval.E57_METHODS), 18)
        for p, u in (("e56-1", "e56"), ("e57-3", "e57"), ("e58-0", "e58")):
            self.assertEqual(push_parts(p), (u, "matched", int(p[-1])))
        for recipe, skip, copy in pusheval.E56_ROWS.values():
            pusheval.parse_combo(recipe)
            self.assertTrue(set(skip) <= {449} and set(copy) <= {449})
        b = object.__new__(pusheval.PushEvalBackend)
        seen = []
        orig = pusheval.PushEvalBackend._run_combo
        pusheval.PushEvalBackend._run_combo = lambda self, row, seed, method, count, anchor224=False, skip=(), copy_at=(674, 449): (seen.append((method, skip, copy_at)), torch.zeros(1))[1]
        try:
            b.run_push({}, 0, "ladB_7_3a", {})
            b.run_push({}, 0, "ladB_3b", {})
        finally:
            pusheval.PushEvalBackend._run_combo = orig
        self.assertEqual(seen, [("combo_late_n2_e030_p075_rboth", (449,), (449,)), ("combo_late_n2_e030_p075", (449,), (674, 449))])

    def test_whole_image_training_data(self) -> None:
        data = dict(images={"M": np.zeros((2, 1, 4, 4), np.float16), "x674": np.ones((2, 4, 4, 4), np.float16)}, d=np.ones((2, 4, 4, 4)))
        w = pushnet.whole_image(data)
        self.assertTrue((w["images"]["M"] == 1).all() and (data["images"]["M"] == 0).all())
        self.assertIs(w["images"]["x674"], data["images"]["x674"])


class E60Tests(unittest.TestCase):
    def backend(self):
        from types import SimpleNamespace
        b = object.__new__(pushdata.PushDataBackend)
        ac = torch.linspace(0.999, 0.01, 1000)
        sched = SimpleNamespace(alphas_cumprod=ac)
        sched.add_noise = lambda clean, eps, t: ac[t].sqrt().view(-1, 1, 1, 1) * clean + (1 - ac[t]).sqrt().view(-1, 1, 1, 1) * eps
        b.scheduler = sched
        obj = lambda v, t: (v * torch.arange(v.numel()).view_as(v)).sum() * 1e-3
        b.functions = lambda row: (None, obj, lambda x, t, a: (0.3 * x, None), lambda x, t: 0.1 * x)
        return b, obj

    def test_shared_unguided_path_matches_separate_runs(self) -> None:
        from guidance_benchmark.pixart.response.trajectory import advance
        b, obj = self.backend()
        z = torch.ones(1, 4, 8, 8) * 0.5
        opts = dict(conditional=lambda x, t, a: (0.3 * x, None), unconditional=lambda x, t: 0.1 * x)
        targets, eu = b.window_targets({}, z)
        self.assertEqual(sorted(targets), ["B", "C", "D", "E"])
        with torch.no_grad():
            u, _ = advance(z, b.scheduler, None, pushdata.TO449, obj, **opts)
        self.assertAlmostEqual(eu, float(obj(u.to(torch.float16), 449)), places=4)
        g, _ = advance(z, b.scheduler, None, pushdata.TO449, obj, (764, 719, 674, 629, 584), 0.06, **opts)  # window D = steps 4-8
        d_ref = g.to(torch.float16).float() - u.to(torch.float16).float()
        self.assertTrue(torch.allclose(targets["D"][0], d_ref, atol=1e-3))
        for name, (d, _) in targets.items():
            self.assertTrue(torch.isfinite(d).all())
            self.assertGreater(float(d.abs().max()), 0.0, name)

    def test_parts_roots_and_methods(self) -> None:
        self.assertEqual(push_parts("e60-data-shard-3"), ("e60", "data", 3))
        self.assertEqual(push_root("e60-data-shard-3", 0), pushdata.OUT60 / "shard-3")
        self.assertEqual(push_parts("e60-D-2"), ("e60", "matched", 2))
        self.assertEqual(push_root("e60-D-2", 1), Path("results/E60-shifted-window-students/D/confirm-replicate-1/shard-2"))
        with self.assertRaises(ValueError):
            push_parts("e60-A-0")
        self.assertEqual(pushdata.TO449[-1] - 45, 449)
        for w, a in pushdata.WINDOWS60.items():
            teacher = pusheval.E60_METHODS[w][2]
            self.assertEqual(pusheval.box_window(teacher), pushdata.TO449[a - 1:a + 4])

    def test_prefix_routes_to_run_a_recipe_with_window_network(self) -> None:
        b = object.__new__(pusheval.PushEvalBackend)
        seen = []
        b.run_runa_student = lambda row, seed, count, late=True, anchor=False: (seen.append((late, b.window_net)), torch.zeros(1))[1]
        b.run_push({}, 0, "winD_runa_push_p075", {})
        b.run_push({}, 0, "winE_runa_push_p075_nolate", {})
        self.assertEqual(seen, [(True, "D"), (False, "E")])
        self.assertIsNone(b.window_net)

    def test_loader_reads_the_named_target(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "prompts").mkdir()
            ex = {k: np.zeros((2, 4, 64, 64), np.float16) for k in ("x449", "clean")}
            ex.update({k: np.zeros((2, 64, 64), np.float16) for k in ("attention", "box", "M")})
            ex["nudge449"] = np.zeros((2, 4, 64, 64), np.float32)
            np.savez(root / "prompts" / "00000.npz", **ex, d_B=np.ones((2, 4, 64, 64), np.float16), d_D=2 * np.ones((2, 4, 64, 64), np.float16),
                     meta=np.zeros((2, 6)), text=np.zeros((120, 8), np.float16), text_mask=np.ones(120, np.int8), object_tokens=np.zeros(120, np.int8), index=np.int64(0))
            data = pushnet.load_examples([root], pushnet.SECOND, "d_D")
            self.assertEqual(float(data["d"].max()), 2.0)
            self.assertEqual(len(data["d"]), 2)


class E60SubmitTests(unittest.TestCase):
    def test_approval_soft_stop_and_window_flag(self) -> None:
        from guidance_benchmark.pixart.response_unet import run
        from guidance_benchmark.pixart.response_unet.core import config
        base = config()
        plan = run.check_approval(0, base, "e60")  # must accept the base config, as every job checks
        self.assertEqual(plan["status"], "approved_e60")
        e60 = json.loads(Path("experiments/E60-shifted-window-students/config.json").read_text())
        self.assertEqual(run.soft_stop_for("e60-data-shard-3", base), e60["soft_stop_seconds"])
        self.assertEqual(run.soft_stop_for("e60-D-1", base), base["soft_stop_seconds"])
        self.assertEqual(run.soft_stop_for(None, base), base["soft_stop_seconds"])
        script = Path("scripts/active/run_push_scc.sh").read_text()
        self.assertIn('${PUSH_WINDOW:+--window "$PUSH_WINDOW"}', script)


class E61Tests(unittest.TestCase):
    def test_window_ladder_rows_parts_and_dispatch(self) -> None:
        d = pusheval.E61_METHODS["D"]
        self.assertEqual(len(d), 17)  # 18 window-F rows - 2 shared (no push) + 7·3-i
        self.assertNotIn("winD_ladA_2b", d)
        self.assertIn("winD_ladA_7_3a", d)
        self.assertEqual(push_parts("e61-D-2"), ("e61", "matched", 2))
        self.assertEqual(push_root("e61-D-2", 1), Path("results/E61-window-ladders/D/confirm-replicate-1/shard-2"))
        b = object.__new__(pusheval.PushEvalBackend)
        seen = []
        b.run_runa_student = lambda row, seed, count, **kw: (seen.append((b.window_net, kw)), torch.zeros(1))[1]
        b.run_push({}, 0, "winD_ladA_6", {})
        b.run_push({}, 0, "winD_ladA_7_3a", {})
        self.assertEqual(seen[0], ("D", pusheval.E57_ROWS["ladA_6"]))
        self.assertEqual(seen[1], ("D", dict(anchor=True, copy_at=(224,))))
        self.assertIsNone(b.window_net)


class E61RegionsFixTests(unittest.TestCase):
    def test_parts_and_root(self) -> None:
        self.assertEqual(push_parts("e61r-E-3"), ("e61r", "matched", 3))
        self.assertEqual(push_root("e61r-E-3", 0), Path("results/E61-window-ladders/regions-fix/E/confirm-replicate-0/shard-3"))


class A31Tests(unittest.TestCase):
    def test_parts_root_and_rows(self) -> None:
        from guidance_benchmark.pixart.response_unet import trace
        self.assertEqual(push_parts("a31-trace"), ("a31", "trace", -1))
        self.assertEqual(push_root("a31-trace", 0), Path("results/A31-generation-strips"))
        ids = list(range(1000, 2024))
        rows = trace.a31_rows(ids)
        self.assertEqual(rows, trace.a31_rows(list(reversed(ids))))  # fixed draw, independent of input order
        self.assertEqual(len(rows), 8)
        self.assertEqual(len(set(rows)), 8)
        self.assertEqual(rows, sorted(rows))
        self.assertTrue(set(rows) <= set(ids))

    def test_teacher_windows_match_registered_guidance(self) -> None:
        from guidance_benchmark.pixart.layout.protocol import WINDOWS
        from guidance_benchmark.pixart.response_unet import trace
        for w, (a, b) in trace.A31_WINDOWS.items():
            arm = trace.window_arm(w)
            self.assertEqual(arm.times, pusheval.box_window(f"teacher_box_s{a}_{b}"))
            self.assertAlmostEqual(arm.local_strength, 0.06)  # the per-step nudge of run_teacher_runb_box
        self.assertEqual(trace.window_arm("A").times, WINDOWS[0])  # run-B box teacher (window A)
        self.assertEqual(trace.window_arm("F").times, WINDOWS[1])  # the table's guided teacher (window F)
        self.assertEqual(trace.window_arm("D").times, (764, 719, 674, 629, 584))

    def test_hooked_methods_are_registered_generators(self) -> None:
        from guidance_benchmark.pixart.response_unet import trace
        hooked = trace.a31_hooked()
        self.assertEqual(len(hooked), 13)
        self.assertEqual(len(set(hooked)), 13)
        for m in hooked:
            base = m[5:] if m[:3] == "win" and m[4:5] == "_" else m
            known = (base in pusheval.E57_ROWS or base in pusheval.LAD_EXTRA or base == pusheval.RUNA_NOLATE
                     or base in pusheval.E55_COPY or base.startswith("combo_"))
            self.assertTrue(known, m)
        self.assertIn("winD_ladA_7_6", hooked)
        self.assertIn("winD_runa_push_p075_nolate", hooked)


class A32Tests(unittest.TestCase):
    def test_parts_rows_and_ladder(self) -> None:
        from guidance_benchmark.pixart.response_unet import trace
        self.assertEqual(push_parts("a32-trace"), ("a32", "trace", -1))
        self.assertEqual(push_root("a32-trace", 0), Path("results/A32-hydrant-strips"))
        self.assertEqual(trace.A32_ROWS, (558436, 541911))
        ladder = trace.a32_ladder()
        self.assertFalse(set(ladder) & set(trace.a31_hooked()))
        self.assertEqual(len(ladder), 17)  # 17 window-D ladder rows + 3a + 2b, minus ladA_6 and ladA_7_6 already traced
        self.assertIn("winD_ladA_5c", ladder)
        self.assertIn("winD_runa_push_p075", ladder)
        self.assertIn("ladA_2b", ladder)
