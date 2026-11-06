"""STUDY1 GLIGEN pair: slow (PNDM, 50 steps) vs fast (+ LCM-LoRA, 4 steps).

Every run shares each prompt's initial latent. One image = one atomic set of
files (png, feature npy, json last), so a stopped job resumes without redoing
finished images. Inference only.
"""

from __future__ import annotations
import argparse
import json
import os
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import numpy as np
from guidance_benchmark.studies.box_conditioned import data

GLIGEN = ("masterful/gligen-1-4-generation-text-box", "d2820dc1e9ba6ca082051ce79cfd3eb468ae2c83")
LCM_LORA = ("latent-consistency/lcm-lora-sdv1-5", "cf2fced511dbe7e26c8d1d397e728fbab875db4b")
OUT = Path("results/STUDY1-box-conditioned-distilled-pairs/gligen")
# name: (fast?, steps, cfg, box beta, noise stream)
RUNS: dict[str, tuple[bool, int, float, float, str]] = {
    "slow": (False, 50, 7.5, 0.3, "main"),
    "fast": (True, 4, 1.0, 0.3, "main"),
    "slow_at_4": (False, 4, 7.5, 0.3, "main"),
    "fast_box_all": (True, 4, 1.0, 1.0, "main"),
    "fast_box_off": (True, 4, 1.0, 0.0, "main"),
    "slow_box_off": (False, 50, 7.5, 0.0, "main"),
    "reference": (False, 50, 7.5, 0.0, "reference"),
    # Addendum A: box read only in a chosen window (beta 1.0 so the pipeline never switches it off itself).
    "slow_mid": (False, 50, 7.5, 1.0, "main"),
    "slow_late": (False, 50, 7.5, 1.0, "main"),
    "slow_pixart_window": (False, 50, 7.5, 1.0, "main"),
    "fast_mid": (True, 4, 1.0, 1.0, "main"),
    "fast_late": (True, 4, 1.0, 1.0, "main"),
}
# run: (call index i, timestep t, number of model calls n) -> is the box read at this call?
WINDOWS = {
    "slow_mid": lambda i, t, n: int(0.3 * n) <= i < int(0.6 * n),
    "slow_late": lambda i, t, n: i >= int(0.6 * n),
    "slow_pixart_window": lambda i, t, n: 494 <= t <= 674,
    "fast_mid": lambda i, t, n: i == 1,
    "fast_late": lambda i, t, n: i >= 2,
}


class BoxWindow:
    """Switches GLIGEN's box layers per model call; inactive outside windowed runs."""

    def __init__(self, unet: Any) -> None:
        from diffusers.models.attention import GatedSelfAttentionDense

        self.allowed: set[int] | None = None
        self.call = -1
        self.used: list[int] = []
        unet.register_forward_pre_hook(self._count)
        self.layers = [m for m in unet.modules() if type(m) is GatedSelfAttentionDense]
        if not self.layers:
            raise ValueError("no GLIGEN box layers found")
        for m in self.layers:
            m.register_forward_pre_hook(self._gate)

    def _count(self, module: Any, args: Any) -> None:
        self.call += 1
        if self.allowed is not None and self.call in self.allowed:
            self.used.append(self.call)

    def _gate(self, module: Any, args: Any) -> None:
        if self.allowed is not None:
            module.enabled = self.call in self.allowed

    def arm(self, allowed: set[int] | None) -> None:
        self.allowed, self.call, self.used = allowed, -1, []


def window_calls(run: str, scheduler: Any, steps: int) -> set[int] | None:
    """Model-call indices where the box is read, from the run's own timestep list."""
    if run not in WINDOWS:
        return None
    copy = type(scheduler).from_config(scheduler.config)
    copy.set_timesteps(steps)
    ts = [int(t) for t in copy.timesteps]
    return {i for i, t in enumerate(ts) if WINDOWS[run](i, t, len(ts))}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write(path: Path, write: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    os.replace(tmp, path)


def done(run_dir: Path, row: dict[str, Any]) -> bool:
    return (run_dir / f"{row['image_id']}.json").exists()


def save(run_dir: Path, row: dict[str, Any], image: np.ndarray, score: dict[str, Any], feature: np.ndarray, meta: dict[str, Any]) -> None:
    from PIL import Image

    run_dir.mkdir(parents=True, exist_ok=True)
    stem = run_dir / str(row["image_id"])
    atomic_write(stem.with_suffix(".png"), lambda p: Image.fromarray(image).save(p, format="PNG"))
    atomic_write(stem.with_suffix(".npy"), lambda p: np.save(open(p, "wb"), feature.astype(np.float32)))
    record = dict(row=row, score=score, meta=meta)
    atomic_write(stem.with_suffix(".json"), lambda p: p.write_text(json.dumps(record, default=float)))


def load_pipeline(device: str) -> tuple[Any, dict[str, Any]]:
    import torch
    from diffusers import LCMScheduler, StableDiffusionGLIGENPipeline, StableDiffusionPipeline

    pipe = StableDiffusionGLIGENPipeline.from_pretrained(
        GLIGEN[0], revision=GLIGEN[1], variant="fp16", torch_dtype=torch.float16, safety_checker=None, requires_safety_checker=False
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    default = pipe.scheduler
    # The GLIGEN pipeline has no LoRA loader, so the LCM-LoRA is attached to its UNet directly (needs peft).
    lora, alphas = StableDiffusionPipeline.lora_state_dict(LCM_LORA[0], revision=LCM_LORA[1], weight_name="pytorch_lora_weights.safetensors")
    StableDiffusionPipeline.load_lora_into_unet(lora, alphas, pipe.unet, adapter_name="lcm")
    lora_layers = sum(1 for _, m in pipe.unet.named_modules() if hasattr(m, "lora_A") and "lcm" in getattr(m, "lora_A", {}))
    if lora_layers == 0:
        raise ValueError("LCM-LoRA attached to no UNet layers")
    info = dict(default_scheduler=type(default).__name__, lora_layers=lora_layers, lora_tensors=len(lora))
    pipe._study_schedulers = dict(slow=default, fast=LCMScheduler.from_config(default.config))
    pipe._study_window = BoxWindow(pipe.unet)
    return pipe, info


def configure(pipe: Any, fast: bool) -> None:
    pipe.scheduler = pipe._study_schedulers["fast" if fast else "slow"]
    if fast:
        pipe.unet.enable_adapters()
    else:
        pipe.unet.disable_adapters()


def generate(pipe: Any, row: dict[str, Any], run: str, device: str) -> tuple[np.ndarray, dict[str, Any]]:
    import torch

    fast, steps, cfg, beta, stream = RUNS[run]
    seed = data.noise_seed(row, stream)
    latents = torch.randn((1, 4, 64, 64), generator=torch.Generator("cpu").manual_seed(seed), dtype=torch.float32).to(device, torch.float16)
    torch.cuda.synchronize()
    start = time.perf_counter()
    allowed = window_calls(run, pipe.scheduler, steps)
    pipe._study_window.arm(allowed)
    out = pipe(
        prompt=row["prompt"],
        gligen_phrases=[row["category"]],
        gligen_boxes=[data.normalized_box(row)],
        gligen_scheduled_sampling_beta=beta,
        num_inference_steps=steps,
        guidance_scale=cfg,
        latents=latents,
        generator=torch.Generator(device).manual_seed(seed),
        height=512,
        width=512,
        output_type="np",
    ).images[0]
    torch.cuda.synchronize()
    image = (np.clip(out, 0, 1) * 255).round().astype(np.uint8)
    window = sorted(pipe._study_window.used) if allowed is not None else None
    if allowed is not None and set(window) != allowed:
        raise ValueError(f"box window not applied as registered for {run}")
    pipe._study_window.arm(None)
    return image, dict(run=run, seed=seed, steps=steps, cfg=cfg, beta=beta, fast=fast, box_calls=window, seconds=time.perf_counter() - start)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=0, help="smoke test: first N rows per run")
    parser.add_argument("--expected-commit", required=True)
    args = parser.parse_args()
    import torch
    from guidance_benchmark.pixart.layout.assets import cache_path, preflight
    from guidance_benchmark.pixart.layout.guidance import AlgorithmFailure
    from guidance_benchmark.pixart.student.metrics import PlacementEvaluator

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], text=True).strip()
    if commit != args.expected_commit or dirty or not os.environ.get("JOB_ID"):
        raise ValueError("clean expected commit inside an SCC job required")
    rows = data.study_rows(data.eligible())
    data.check_confirmation(rows)
    if len(rows) != 813:
        raise ValueError(f"expected 813 study rows, got {len(rows)}")
    if args.limit:
        rows = rows[: args.limit]
    out = OUT if not args.limit else OUT.parent / "gligen-smoke"
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    run_meta: dict[str, Any] = dict(start=now(), job_id=os.environ["JOB_ID"], commit=commit, host=platform.node(), gpu=torch.cuda.get_device_name(), rows=len(rows), runs=RUNS, models=dict(gligen=GLIGEN, lcm_lora=LCM_LORA), status="running")
    (out / f"run-{os.environ['JOB_ID']}.json").write_text(json.dumps(run_meta, indent=2))
    counts: dict[str, int] = {}
    try:
        checked = preflight(cache_path(), Path("data/coco2017-prompts"))
        evaluator = PlacementEvaluator(checked)
        pipe, info = load_pipeline(device)
        run_meta.update(pipeline=info)
        for run in RUNS:
            configure(pipe, RUNS[run][0])
            run_dir = out / run
            for row in rows:
                if done(run_dir, row):
                    continue
                image, meta = generate(pipe, row, run, device)
                try:
                    score, feature = evaluator.evaluate(image, row)
                except AlgorithmFailure as exc:  # isolated: recorded as an invalid image, run continues
                    score, feature = dict(valid=False, error=str(exc)), np.full(2048, np.nan, dtype=np.float32)
                save(run_dir, row, image, score, feature, meta)
            counts[run] = sum(done(run_dir, r) for r in rows)
        run_meta.update(status="completed", counts=counts, peak_memory_bytes=torch.cuda.max_memory_allocated())
    except BaseException as exc:
        run_meta.update(status="failed", error=f"{type(exc).__name__}: {str(exc)[:2000]}", counts=counts)
        raise
    finally:
        run_meta.update(end=now())
        (out / f"run-{os.environ['JOB_ID']}.json").write_text(json.dumps(run_meta, indent=2, default=str))


if __name__ == "__main__":
    main()
