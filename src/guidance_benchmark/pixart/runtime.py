"""Bounded timing/checkpoint hooks; real model execution is restricted to SCC smoke."""

from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from torch import nn

from guidance_benchmark.core.io import _atomic_json, _atomic_torch_save
from guidance_benchmark.pixart.annotations import digest


def rng_state(use_cuda: bool = False) -> dict[str, Any]:
    return dict(
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if use_cuda else [],
        numpy=np.random.get_state(),
        python=random.getstate(),
    )


def restore_rng(state: dict[str, Any]) -> None:
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        if len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("checkpoint CUDA RNG count mismatch")
        torch.cuda.set_rng_state_all([v.cpu() for v in state["cuda"]])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])


class Checkpoint:
    def __init__(self, root: Path, fingerprint: dict[str, Any]) -> None:
        self.root = root
        self.fingerprint = fingerprint
        root.mkdir(parents=True, exist_ok=True)

    def save(self, state: dict[str, Any]) -> None:
        # Write the inactive slot, then atomically publish the pointer. The prior
        # committed slot stays intact even if either write is interrupted.
        step = state["step"]
        path = self.root / f"checkpoint-slot-{step % 2}.pt"
        pointer = self.root / "latest.json"
        if pointer.exists() and json.loads(pointer.read_text())["file"] == path.name:
            raise ValueError("refuse to overwrite the active recovery slot")
        _atomic_torch_save(state, path)
        _atomic_json(
            dict(fingerprint=self.fingerprint, sha256=digest(path), file=path.name),
            self.root / "latest.json",
        )

    def latest(self) -> dict[str, Any] | None:
        pointer = self.root / "latest.json"
        if not pointer.exists():
            return None
        meta = json.loads(pointer.read_text())
        if (
            meta["fingerprint"] != self.fingerprint
            or Path(meta["file"]).name != meta["file"]
        ):
            raise ValueError("resume fingerprint/path mismatch")
        path = self.root / meta["file"]
        if digest(path) != meta["sha256"]:
            raise ValueError("checkpoint integrity mismatch")
        return torch.load(path, map_location="cpu", weights_only=False)


class CachedEncoder(nn.Module):
    def __init__(self, entries: dict[str, torch.Tensor]) -> None:
        super().__init__()
        self.entries = entries
        self.device = torch.device("cpu")

    @staticmethod
    def key(ids: torch.Tensor, mask: torch.Tensor) -> str:
        return hashlib.sha256(
            ids.cpu().numpy().tobytes() + mask.cpu().numpy().tobytes()
        ).hexdigest()

    def to(self, device: Any, *args: Any, **kwargs: Any) -> CachedEncoder:
        self.device = torch.device(device)
        return self

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor, **kwargs: Any
    ) -> tuple[torch.Tensor]:
        rows = [
            self.entries[self.key(ids, mask)]
            for ids, mask in zip(input_ids, attention_mask)
        ]
        return (torch.stack(rows).to(self.device),)


class Hooks:
    def __init__(
        self, root: Path, fingerprint: dict[str, Any], precomputed: bool = False
    ) -> None:
        self.root, self.fingerprint, self.precomputed = root, fingerprint, precomputed

    def load_encoder(self, factory: Any, model: str, **kwargs: Any) -> Any:
        encoder = factory.from_pretrained(model, **kwargs)
        if not self.precomputed:
            return encoder
        from transformers import T5Tokenizer

        tokenizer = T5Tokenizer.from_pretrained(
            model, subfolder="tokenizer", local_files_only=True
        )
        prompts = [
            json.loads(line)["prompt"]
            for line in Path(self.fingerprint["prompt_file"]).read_text().splitlines()
        ]
        prompts += [
            "",
            "A photo of a cat",
            "A photo of a dog",
            "A photo of a panda",
            "A photo of a pikachu",
        ]
        entries = {}
        encoder.eval().to("cuda")
        with torch.no_grad():
            for prompt in prompts:
                tokens = tokenizer(
                    [prompt],
                    padding="max_length",
                    max_length=120,
                    truncation=True,
                    return_tensors="pt",
                )
                key = CachedEncoder.key(tokens.input_ids[0], tokens.attention_mask[0])
                if key not in entries:
                    entries[key] = encoder(
                        tokens.input_ids.cuda(),
                        attention_mask=tokens.attention_mask.cuda(),
                        return_dict=False,
                    )[0][0].cpu()
        del encoder
        import gc

        gc.collect()
        torch.cuda.empty_cache()
        return CachedEncoder(entries)

    def start(self, context: dict[str, Any]) -> Runtime:
        return Runtime(context, self.root, self.fingerprint, self.precomputed)


class Runtime:
    def __init__(
        self,
        context: dict[str, Any],
        root: Path,
        fingerprint: dict[str, Any],
        precomputed: bool,
    ) -> None:
        self.context = context
        self.root = root
        self.checkpoint = Checkpoint(root, fingerprint)
        accelerator = context["accelerator"]
        self.cuda = accelerator.device.type == "cuda"
        self.models = {
            name: accelerator.unwrap_model(context[name])
            for name in ("unet", "unet_fake")
        }
        self.optimizers = {name: context[name] for name in ("optimizer", "optimizer_d")}
        self.scheduler = context["lr_scheduler"]
        self.scaler = accelerator.scaler
        self.next_step = 0
        self.timings: list[float] = []
        self.pending_rng = None
        saved = self.checkpoint.latest()
        if saved:
            for name, model in self.models.items():
                model.load_state_dict(saved["models"][name])
            for name, optimizer in self.optimizers.items():
                optimizer.load_state_dict(saved["optimizers"][name])
            self.scheduler.load_state_dict(saved["scheduler"])
            if self.scaler is not None:
                self.scaler.load_state_dict(saved["scaler"])
            self.next_step, self.timings, self.pending_rng = (
                saved["step"],
                saved["timings"],
                saved["rng"],
            )
        self.precomputed = precomputed
        self.skipped = saved.get("optimizer_step_skipped", []) if saved else []
        self.peak_allocated = saved.get("peak_allocated", 0) if saved else 0
        self.peak_reserved = saved.get("peak_reserved", 0) if saved else 0

    def batches(self, loader: Any) -> Iterator[tuple[int, Any]]:
        # No shuffle/workers; reconstruct iterator, skip completed batches, then
        # restore RNG after tokenization/iterator setup before generating any noise.
        initial = (
            self.pending_rng if self.pending_rng is not None else rng_state(self.cuda)
        )
        for step, batch in enumerate(loader):
            if step >= self.checkpoint.fingerprint["iterations"]:
                break
            if step < self.next_step:
                continue
            if initial is not None:
                restore_rng(initial)
                initial = None
            if self.cuda:
                torch.cuda.synchronize()
            self.started = time.perf_counter()
            yield step, batch

    def completed(self, step: int, context: dict[str, Any]) -> None:
        if self.cuda:
            torch.cuda.synchronize()
        for name in ("loss_score", "loss_instruct", "loss_nsp"):
            if not torch.isfinite(context[name]).all():
                raise ValueError("nonfinite smoke training loss: " + name)
        self.timings.append(time.perf_counter() - self.started)
        if self.cuda:
            self.peak_allocated = max(
                self.peak_allocated, torch.cuda.max_memory_allocated()
            )
            self.peak_reserved = max(
                self.peak_reserved, torch.cuda.max_memory_reserved()
            )
        self.skipped.append(
            {
                name: bool(getattr(opt, "step_was_skipped", False))
                for name, opt in self.optimizers.items()
            }
        )
        state = dict(
            step=step,
            optimizer_step_skipped=self.skipped,
            models={name: model.state_dict() for name, model in self.models.items()},
            optimizers={
                name: optimizer.state_dict()
                for name, optimizer in self.optimizers.items()
            },
            scheduler=self.scheduler.state_dict(),
            scaler=self.scaler.state_dict() if self.scaler else None,
            rng=rng_state(self.cuda),
            timings=self.timings,
            peak_allocated=self.peak_allocated,
            peak_reserved=self.peak_reserved,
        )
        if (
            step % self.checkpoint.fingerprint["checkpoint_interval"] == 0
            or step == self.checkpoint.fingerprint["iterations"]
        ):
            self.checkpoint.save(state)
        _atomic_json(
            dict(
                status="training",
                optimizer_step_skipped=self.skipped,
                step=step,
                seconds_per_iteration=self.timings,
                mean_seconds_per_iteration=sum(self.timings) / len(self.timings),
                peak_allocated_bytes=self.peak_allocated,
                peak_reserved_bytes=self.peak_reserved,
                gpu=torch.cuda.get_device_name() if self.cuda else "cpu-fixture",
                gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory
                if self.cuda
                else 0,
                cuda_runtime=torch.version.cuda,
                cpu_threads=torch.get_num_threads(),
                interop_threads=torch.get_num_interop_threads(),
                parameters={
                    name: sum(p.numel() for p in model.parameters())
                    for name, model in self.models.items()
                },
                t5_on_gpu=not self.precomputed,
                effective_student_lr=self.optimizers["optimizer"].param_groups[0]["lr"],
                effective_fake_lr=self.optimizers["optimizer_d"].param_groups[0]["lr"],
            ),
            self.root / "timing.json",
        )
