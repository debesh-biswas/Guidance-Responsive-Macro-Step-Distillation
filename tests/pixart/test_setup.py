from __future__ import annotations

import copy
import ast
import hashlib
import json
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from guidance_benchmark.pixart import adapter
from guidance_benchmark.pixart.annotations import (
    POLICY,
    matches,
    prepare,
    records,
    rescale,
)
from guidance_benchmark.pixart.runtime import CachedEncoder, Checkpoint, Runtime
from guidance_benchmark.pixart.smoke import validate_gpu_memory, variant
from guidance_benchmark.pixart.sampling import save_grids


def fixture() -> tuple[dict, dict, dict]:
    train = {"annotations": [dict(image_id=99, id=1, caption="training caption")]}
    captions = {
        "annotations": [
            dict(image_id=i, id=i, caption="A CAT on a mat") for i in (1, 2, 3)
        ]
    }
    instances = {
        "categories": [dict(id=1, name="cat")],
        "images": [dict(id=i, width=100, height=200) for i in (1, 2, 3)],
        "annotations": [
            dict(id=i, image_id=i, category_id=1, bbox=[10, 20, 40, 50], iscrowd=0)
            for i in (1, 2, 3)
        ],
    }
    return train, captions, instances


class DataTests(unittest.TestCase):
    def test_prepare_idempotency_and_frozen_artifact_rejection(self) -> None:
        train, captions, instances = fixture()
        train["annotations"][0]["image_id"] = 10000
        captions["annotations"] = [
            dict(image_id=i, id=i, caption="A cat") for i in range(512)
        ]
        instances["images"] = [dict(id=i, width=100, height=200) for i in range(512)]
        instances["annotations"] = [
            dict(id=i, image_id=i, category_id=1, bbox=[10, 20, 40, 50], iscrowd=0)
            for i in range(512)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "input", Path(tmp) / "output"
            source.mkdir()
            for name, value in zip(
                (
                    "captions_train2017.json",
                    "captions_val2017.json",
                    "instances_val2017.json",
                ),
                (train, captions, instances),
            ):
                (source / name).write_text(json.dumps(value))
            first = prepare(source, output)
            self.assertEqual(first, prepare(source, output))
            (output / "selection.jsonl").write_text("corrupt\n")
            with self.assertRaisesRegex(ValueError, "artifact differs"):
                prepare(source, output)
            train["annotations"][0]["caption"] = "changed"
            (source / "captions_train2017.json").write_text(json.dumps(train))
            with self.assertRaisesRegex(ValueError, "preparation differs"):
                prepare(source, output)

    def test_matching_boxes_and_deterministic_image_disjoint_split(self) -> None:
        self.assertTrue(matches("A CAT, on the mat", "cat"))
        self.assertFalse(matches("cattle scatter", "cat"))
        self.assertFalse(matches("cats", "cat"))
        self.assertEqual(
            rescale([10, 20, 40, 50], 100, 200), [51.2, 51.2, 256.0, 179.2]
        )
        for box in (
            [-1, 0, 1, 1],
            [0, 0, 0, 1],
            [99, 0, 2, 1],
            [float("nan"), 0, 1, 1],
        ):
            with self.assertRaises(ValueError):
                rescale(box, 100, 200)
        policy = POLICY | dict(selection_count=1, confirmation_count=1)
        args = fixture()
        first = records(*args, policy=policy)
        self.assertEqual(first, records(*args, policy=policy))
        self.assertNotEqual(
            first["selection"][0]["image_id"], first["confirmation"][0]["image_id"]
        )
        altered = copy.deepcopy(args)
        altered[0]["annotations"][0]["image_id"] = 1
        with self.assertRaisesRegex(ValueError, "overlap"):
            records(*altered, policy=policy)

    def test_duplicate_categories_and_crowds_excluded(self) -> None:
        train, captions, instances = fixture()
        instances["annotations"].append(
            dict(id=10, image_id=1, category_id=1, bbox=[0, 0, 50, 50], iscrowd=1)
        )
        rows = records(
            train,
            captions,
            instances,
            policy=POLICY | dict(selection_count=1, confirmation_count=1),
        )
        self.assertEqual(
            {
                r["image_id"]
                for name in ("selection", "confirmation")
                for r in rows[name]
            },
            {2, 3},
        )


class StateTests(unittest.TestCase):
    def test_nominal_48gb_a40_reserved_memory_accepted_and_smaller_cards_rejected(
        self,
    ) -> None:
        for capacity in (46068 * 1024**2, 44 * 1024**3, 48 * 1024**3, 80 * 1024**3):
            with self.subTest(accepted_bytes=capacity):
                validate_gpu_memory(capacity)
        for capacity in (44 * 1024**3 - 1, 40 * 1024**3, 24 * 1024**3, 16 * 1024**3):
            with self.subTest(rejected_bytes=capacity):
                with self.assertRaisesRegex(ValueError, "48GB-class"):
                    validate_gpu_memory(capacity)

    def test_atomic_two_slot_recovery_mismatch_and_corruption(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            store = Checkpoint(path, {"source": "fixed"})
            self.assertIsNone(store.latest())
            store.save(dict(step=1, model=torch.ones(2)))
            previous = (path / "latest.json").read_bytes()
            with patch(
                "guidance_benchmark.pixart.runtime._atomic_json",
                side_effect=RuntimeError("interrupt before pointer"),
            ):
                with self.assertRaises(RuntimeError):
                    store.save(dict(step=2, model=torch.zeros(2)))
            self.assertEqual((path / "latest.json").read_bytes(), previous)
            self.assertEqual(store.latest()["step"], 1)
            store.save(dict(step=2, model=torch.zeros(2)))
            self.assertEqual(store.latest()["step"], 2)
            self.assertEqual(len(list(path.glob("checkpoint-slot-*.pt"))), 2)
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                Checkpoint(path, {"source": "changed"}).latest()
            meta = json.loads((path / "latest.json").read_text())
            (path / meta["file"]).write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError, "integrity"):
                store.latest()

    def test_runtime_roundtrip_restores_models_optimizers_and_rng_after_batch_skip(
        self,
    ) -> None:
        class Accelerator:
            device = torch.device("cpu")
            scaler = None

            @staticmethod
            def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
                return model

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            torch.manual_seed(5101)
            np.random.seed(51)
            random.seed(51)

            def context() -> dict:
                models = {name: torch.nn.Linear(2, 1) for name in ("unet", "unet_fake")}
                optimizers = {
                    name: torch.optim.AdamW(models[model].parameters(), lr=0.001)
                    for name, model in [
                        ("optimizer", "unet"),
                        ("optimizer_d", "unet_fake"),
                    ]
                }
                return (
                    models
                    | optimizers
                    | dict(
                        accelerator=Accelerator(),
                        lr_scheduler=torch.optim.lr_scheduler.ConstantLR(
                            optimizers["optimizer"], factor=1.0, total_iters=10
                        ),
                    )
                )

            ctx = context()
            fp = dict(checkpoint_interval=1, iterations=2)
            run = Runtime(ctx, root, fp, False)
            for step, batch in run.batches([0, 1]):
                for name, model in [
                    ("optimizer", ctx["unet"]),
                    ("optimizer_d", ctx["unet_fake"]),
                ]:
                    loss = model(torch.randn(2, 2)).square().mean()
                    loss.backward()
                    ctx[name].step()
                    ctx[name].zero_grad()
                run.completed(
                    step + 1, dict(loss_score=loss, loss_instruct=loss, loss_nsp=loss)
                )
                break
            expected_rng = torch.get_rng_state().clone()
            expected = {
                key: {k: v.clone() for k, v in ctx[key].state_dict().items()}
                for key in ("unet", "unet_fake")
            }
            resumed_ctx = context()
            resumed = Runtime(resumed_ctx, root, fp, False)
            step, batch = next(resumed.batches([0, 1]))
            self.assertEqual(step, 1)
            self.assertTrue(torch.equal(torch.get_rng_state(), expected_rng))
            for name, parameters in expected.items():
                for key, value in parameters.items():
                    torch.testing.assert_close(
                        resumed_ctx[name].state_dict()[key], value, atol=0, rtol=0
                    )
            self.assertTrue(resumed_ctx["optimizer"].state)
            self.assertTrue(resumed_ctx["optimizer_d"].state)
            resumed.next_step = 2
            self.assertEqual(list(resumed.batches([0, 1, 2, 3])), [])

    def test_cached_encoder_and_ordered_fallbacks(self) -> None:
        ids = torch.tensor([[1, 2], [3, 4]])
        mask = torch.ones_like(ids)
        values = {
            CachedEncoder.key(i, m): i.float()[:, None] for i, m in zip(ids, mask)
        }
        cache = CachedEncoder(values).to("cpu")
        torch.testing.assert_close(
            cache(ids, attention_mask=mask)[0], ids.float()[:, :, None]
        )
        self.assertFalse(variant(0)["precomputed"])
        self.assertTrue(variant(1)["precomputed"])
        self.assertFalse(variant(1)["adam8"])
        self.assertTrue(variant(2)["adam8"])
        self.assertTrue(variant(3)["checkpointing"])
        self.assertEqual(variant(4)["batch"], 32)
        with self.assertRaises(ValueError):
            variant(5)


class AdapterTests(unittest.TestCase):
    def test_grids_use_existing_tiles_and_require_eight(self) -> None:
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frames = {
                role: [Image.new("RGB", (8, 8), "white") for _ in range(8)]
                for role in ("teacher", "gad", "tdm")
            }
            save_grids(root, frames)
            self.assertEqual(len(list(root.rglob("*.png"))), 4)
            with Image.open(root / "tdm/grid.png") as image:
                self.assertEqual(image.size, (1024, 576))
            with self.assertRaisesRegex(ValueError, "eight"):
                save_grids(root, {"teacher": frames["teacher"][:7]})

    def test_schedules_and_unrecognized_upstream_rejected(self) -> None:
        result = adapter.schedule()
        self.assertEqual(result["student"], [899, 674, 449, 224])
        self.assertEqual(len(result["teacher"]), 20)
        self.assertEqual([len(row["hidden"]) for row in result["intervals"]], [4] * 4)
        self.assertEqual(result["intervals"][0]["hidden"], [854, 809, 764, 719])
        with self.assertRaises(ValueError):
            adapter.schedule(901)
        with self.assertRaises(ValueError):
            adapter.instrument('print("unrecognized")')

    def test_instrumentation_with_static_fixture(self) -> None:
        source = """def example():
    first = dict(betas=(0., 0.95),)
    second = dict(betas=(0., 0.95),)
    loader = dict(
        shuffle=True,
    )
    tracker = dict(
        log_with=args.report_to,
    )
    if True:
        text_encoder = T5EncoderModel.from_pretrained("local")
        accelerator.register_save_state_pre_hook(save_model_hook)
        accelerator.register_load_state_pre_hook(load_model_hook)
    for epoch in range(first_epoch, args.num_train_epochs):
        for step, batch in enumerate(train_dataloader):
            if True:
                if True:
                    if global_step % 50 == 0:
                        pass
                    # NSP:
                    loss_nsp = 1
                    loss = loss_instruct + args.lambda_nsp * loss_nsp
                global_step += 1
"""
        with patch.object(
            adapter, "SCRIPT_SHA", hashlib.sha256(source.encode()).hexdigest()
        ):
            adapted = adapter.instrument(source)
        self.assertIn("betas=(args.adam_beta1, args.adam_beta2)", adapted)
        self.assertIn("shuffle=False", adapted)
        self.assertIn("_runtime.completed", adapted)
        expression = next(
            node.value
            for node in ast.walk(ast.parse(adapted))
            if isinstance(node, ast.keyword) and node.arg == "log_with"
        )
        for requested, expected in (
            ("none", None),
            ("wandb", "wandb"),
            ("tensorboard", "tensorboard"),
        ):
            with self.subTest(report_to=requested):
                actual = eval(
                    compile(ast.Expression(expression), "tracker-option", "eval"),
                    {"args": SimpleNamespace(report_to=requested)},
                )
                self.assertEqual(actual, expected)
        compile(adapted, "static-fixture", "exec")
