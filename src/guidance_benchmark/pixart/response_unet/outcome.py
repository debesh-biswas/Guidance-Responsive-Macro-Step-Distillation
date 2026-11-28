"""E33: fine-tune the E31 push network on the frozen student's own outcome.

Loss per example (registered): Σ_t box energy of student r at its 674/449/224 passes
on the corrected path x674 + Δ, + λ_s · scene change outside M of the final clean latent
vs the plain path, + λ_a · the E28 regression loss to the stored teacher push. Gradients
flow through the frozen student into the network only. Examples are read lazily from
the per-prompt files; selection uses held-out training-pool prompts only.
"""

from __future__ import annotations
import json
import random
import time
from pathlib import Path
from typing import Any, Callable
import numpy as np
import torch
import torch.nn.functional as F
from guidance_benchmark.pixart.layout.guidance import AlgorithmFailure, Capture, box_mask, energy
from guidance_benchmark.pixart.response_unet import pushdata, pushnet
from guidance_benchmark.pixart.response_unet.pusheval import E31_MODELS

UNIT = Path("experiments/E33-outcome-trained-push")
MODELS = Path("results/E33-outcome-trained-push/models")
TIMES = (674, 449, 224)


def student_files(replicate: int) -> list[Path]:
    """Per-prompt files whose data was built with student `replicate`."""
    roots = [pushdata.OUT / f"shard-{k}" for k in range(6) if k % 3 == replicate]
    roots += [pushdata.OUT / f"ext-shard-{k}" for k in range(12) if pushdata.ext_shard_replicate(k) == replicate]
    return sorted(f for r in roots for f in (r / "prompts").glob("*.npz"))


def items(files: list[Path], heldout: list[int]) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]]]:
    train, held = [], []
    for f in files:
        i = int(f.stem)
        n = len(np.load(f)["d"])
        (held if heldout[0] <= i <= heldout[1] else train).extend((f, e) for e in range(n))
    return train, held


def example(path: Path, e: int, scales: dict[str, float], device: str) -> dict[str, Any]:
    z = np.load(path)
    chans = []
    for f in pushnet.FIRST["fields"]:
        a = z[f][e].astype(np.float32)
        chans.append(torch.from_numpy(a if a.ndim == 3 else a[None])[None] / scales[f])
    text = torch.from_numpy(z["text"].astype(np.float32))[None].to(device)
    tmask = torch.from_numpy(z["text_mask"].astype(np.int64))[None].to(device)
    tokens = tuple(int(i) for i in np.flatnonzero(z["object_tokens"]))
    return dict(
        x=torch.cat(chans, 1).to(device), text=text, tmask=tmask, tokens=tokens,
        obj=pushnet.object_embedding(text, torch.from_numpy(z["object_tokens"].astype(np.float32))[None].to(device)),
        x674=torch.from_numpy(z["x674"][e].astype(np.float32))[None].to(device),
        M=torch.from_numpy(z["M"][e].astype(np.float32))[None].to(device),
        d=torch.from_numpy(z["d"][e].astype(np.float32))[None].to(device),
        box=[float(v) for v in z["meta"][e][3:7]],
    )


class StudentPath:
    """Differentiable frozen-student passes with the project's box energy (student cross-attention)."""

    def __init__(self, student: Any, scheduler: Any) -> None:
        self.student, self.scheduler = student, scheduler

    def coefficients(self, device: Any) -> tuple[torch.Tensor, torch.Tensor]:
        return self.scheduler.alphas_cumprod.sqrt().to(device).float(), (1 - self.scheduler.alphas_cumprod).sqrt().to(device).float()

    def forward(self, x: torch.Tensor, t: int, ex: dict[str, Any], with_energy: bool) -> tuple[torch.Tensor, torch.Tensor | None]:
        emb, mask = ex["text"].to(torch.float16), ex["tmask"]

        def call() -> torch.Tensor:
            return self.student(x, timestep=torch.full((1,), t, device=x.device, dtype=torch.long), encoder_hidden_states=emb,
                                encoder_attention_mask=mask, added_cond_kwargs=dict(resolution=None, aspect_ratio=None), return_dict=False)[0].chunk(2, dim=1)[0]

        if not with_energy:
            return call(), None
        with Capture(self.student, ex["tokens"], mask) as cap:
            eps = call()
            e = energy(cap.mass(), box_mask(ex["box"], device=x.device))
        return eps, e

    def step(self, x: torch.Tensor, eps: torch.Tensor, t: int) -> torch.Tensor:
        a, s = self.coefficients(x.device)
        clean = (x.float() - s[t] * eps.float()) / a[t]
        if t < 225:
            return clean
        return self.scheduler.add_noise(clean, eps.float(), torch.full((1,), t - 225, device=x.device, dtype=torch.long)).to(torch.float16)

    def run(self, x: torch.Tensor, ex: dict[str, Any], with_energy: bool) -> tuple[torch.Tensor, list[torch.Tensor]]:
        energies = []
        for t in TIMES:
            eps, e = self.forward(x, t, ex, with_energy)
            if e is not None:
                energies.append(e)
            x = self.step(x, eps, t)
        return x, energies


def scene_term(final: torch.Tensor, plain: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
    return ((1 - M) * (final.float() - plain.float())).square().mean() / plain.float().square().mean().clamp_min(1e-12)


def outcome_loss(model: pushnet.PushNet, path: StudentPath, ex: dict[str, Any], cfg: dict[str, Any]) -> dict[str, torch.Tensor]:
    P, logs = model(ex["x"], ex["text"], ex["tmask"], ex["obj"])
    delta = pushnet.reconstruct(P, logs.exp(), ex["M"])
    with torch.no_grad():
        plain, _ = path.run(ex["x674"].to(torch.float16), ex, False)
    final, energies = path.run((ex["x674"] + delta).to(torch.float16), ex, True)
    T, s = pushnet.direction_target(ex["d"], ex["M"]), pushnet.size_of(ex["d"], ex["M"])
    teacher = (1 - pushnet.masked_cosine(P, T, F.avg_pool2d(ex["M"], 2))).mean() + (logs - s.clamp_min(1e-8).log()).square().mean()
    E = torch.stack(energies).sum()
    S = scene_term(final, plain, ex["M"])
    total = E + cfg["lambda_scene"] * S + cfg["lambda_anchor"] * teacher
    if not torch.isfinite(total):
        raise AlgorithmFailure("nonfinite_outcome_loss")
    return dict(total=total, energy=E, scene=S, teacher=teacher)


def evaluate(model: pushnet.PushNet, path: StudentPath, held: list[tuple[Path, int]], scales: dict[str, float], cfg: dict[str, Any], device: str) -> dict[str, float]:
    model.eval()
    acc: dict[str, list[float]] = {}
    with torch.no_grad():
        for f, e in held:
            out = outcome_loss(model, path, example(f, e, scales, device), cfg)
            for k, v in out.items():
                acc.setdefault(k, []).append(float(v))
    model.train()
    return {k: float(np.mean(v)) for k, v in acc.items()}


def train(student: Any, scheduler: Any, replicate: int, cfg: dict[str, Any], out: Path, stop: Callable[[], bool], pilot: bool = False, device: str = "cuda") -> dict[str, Any]:
    """Resumable fine-tuning of E31 big_all_s{replicate}; keeps the checkpoint with the lowest held-out outcome loss."""
    torch.manual_seed(replicate)
    model, scales, meta = pushnet.load_model(E31_MODELS / f"big_all_s{replicate}", pushnet.FIRST, device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    path = StudentPath(student, scheduler)
    train_items, held_items = items(student_files(replicate), cfg["heldout_range"])
    rng = random.Random(replicate)
    rng.shuffle(train_items)
    rng.shuffle(held_items)
    n_train = cfg["pilot_examples"] if pilot else min(cfg["max_examples"], len(train_items))
    held = held_items[: cfg["pilot_heldout"] if pilot else cfg["heldout_examples"]]
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / "resume.pt"
    pos, best, history = 0, float("inf"), []
    if state_path.exists():
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"]), opt.load_state_dict(st["opt"])
        pos, best, history = st["pos"], st["best"], st["history"]
    if not history:
        history.append(dict(seen=0, **evaluate(model, path, held, scales, cfg, device)))
        best = history[0]["total"]
        pushnet.save(out / "best", dict(model=model, scales=scales), dict(meta, unit="e33", seen=0, init="E31 big_all"))
    t0, accum = time.perf_counter(), cfg["accumulate"]
    while pos < n_train:
        if stop():
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), pos=pos, best=best, history=history), state_path)
            raise InterruptedError("graceful stop: E33 training checkpoint saved")
        f, e = train_items[pos]
        loss = outcome_loss(model, path, example(f, e, scales, device), cfg)["total"] / accum
        loss.backward()
        pos += 1
        if pos % accum == 0 or pos == n_train:
            opt.step()
            opt.zero_grad()
        if pos % cfg["eval_every"] == 0 or pos == n_train:
            h = dict(seen=pos, **evaluate(model, path, held, scales, cfg, device))
            history.append(h)
            if h["total"] < best:
                best = h["total"]
                pushnet.save(out / "best", dict(model=model, scales=scales), dict(meta, unit="e33", seen=pos, init="E31 big_all"))
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), pos=pos, best=best, history=history), state_path)
    seconds = time.perf_counter() - t0
    result = dict(status="replicate_completed", replicate=replicate, pilot=pilot, examples=n_train, heldout_examples=len(held),
                  seconds=seconds, seconds_per_example=seconds / max(n_train, 1), history=history, best_total=best,
                  peak_gpu_bytes=int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None)
    (out / "train-report.json").write_text(json.dumps(result, indent=2))
    return result
