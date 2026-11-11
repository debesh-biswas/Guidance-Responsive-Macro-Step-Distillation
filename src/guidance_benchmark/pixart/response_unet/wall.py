"""E23: quality wall (constrained student nudges, DSG adaptation) and repair oracle.

Dev prompts only. Part B is training-free and teacher-free. Part A's oracle runs
the unguided teacher across 899→449 and is a diagnostic, never a method.
"""

from __future__ import annotations
import hashlib
import re
import time
from pathlib import Path
from typing import Any, Callable
import numpy as np
import torch
import torch.nn.functional as F
from guidance_benchmark.pixart.layout.guidance import AlgorithmFailure
from guidance_benchmark.pixart.layout.storage import Store
from guidance_benchmark.pixart.response.trajectory import advance
from guidance_benchmark.pixart.response_unet import core
from guidance_benchmark.pixart.response_unet.fresh import TIMES, FreshBackend, _sync, score
from guidance_benchmark.pixart.student.controls import collect_units, validate_store
from guidance_benchmark.pixart.student_costate.core import paired_bootstrap
from guidance_benchmark.pixart.student_response import formal

UNIT = Path("experiments/E23-quality-wall-and-repair-oracle")
M1 = "tdm_m1_s899-674-449_n2_e060"
VARIANTS = ("none", "sphere", "lp2", "lp4", "sphlp2")
SIMPLICITY = {"none": 0, "sphere": 1, "lp2": 2, "lp4": 2, "sphlp2": 3, "dsg": 1}
TEACHER_899_TO_449 = tuple(range(899, 449, -45))  # 899 … 494: ten teacher steps, ends at 449


def config() -> dict[str, Any]:
    return formal.load(UNIT / "config.json")


def methods(cfg: dict[str, Any]) -> tuple[str, ...]:
    b = [f"b_{v}_e{round(e * 1000):03d}" for e in cfg["b_eta"] for v in VARIANTS]
    dsg = [f"b_dsg_g{round(g * 100):03d}" for g in cfg["dsg_gr"]]
    a = ["a_student_e120", "a_oracle_e120", "a_oracle_e060", "a_oracle_none"]
    return (*b, *dsg, *a, "tdm_plain", M1, "gad_b_none_e120", "gad_m1_e060", "gad_plain")


def parse(method: str) -> dict[str, Any]:
    student = "gad" if method.startswith("gad_") else "tdm"
    name = method[4:] if student == "gad" else method
    if name in ("plain", "tdm_plain"):
        return dict(family="b", variant="none", eta=0.0, steps=(), student=student)
    if name in (M1, "m1_e060"):
        return dict(family="b", variant="none", eta=0.06, steps=(899, 674, 449), student=student)
    if m := re.fullmatch(r"b_(none|sphere|lp2|lp4|sphlp2)_e(\d+)", name):
        return dict(family="b", variant=m[1], eta=int(m[2]) / 1000, steps=(899, 674, 449), student=student)
    if m := re.fullmatch(r"b_dsg_g(\d+)", name):
        return dict(family="dsg", variant="dsg", gr=int(m[1]) / 100, student=student)
    if m := re.fullmatch(r"a_(student|oracle)_(e\d+|none)", name):
        eta = 0.0 if m[2] == "none" else int(m[2][1:]) / 1000
        return dict(family="a", teacher=m[1] == "oracle", eta=eta, steps=(899, 674) if eta else (), student=student)
    raise ValueError("unregistered E23 method: " + method)


# ---------- pure tensor pieces ----------

def lowpass(g: torch.Tensor, sigma: float) -> torch.Tensor:
    """Per-channel Gaussian blur over the latent grid (reflect padding)."""
    radius = int(3 * sigma)
    k = torch.exp(-0.5 * (torch.arange(-radius, radius + 1, device=g.device, dtype=torch.float32) / sigma) ** 2)
    k = k / k.sum()
    c = g.shape[1]
    x = F.pad(g.float(), (radius, radius, radius, radius), mode="reflect")
    x = F.conv2d(x, k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    return F.conv2d(x, k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)


def constrained_update(x: torch.Tensor, g: torch.Tensor, eta: float, variant: str) -> torch.Tensor:
    """`layout.guidance.nudge` arithmetic, with the registered E23 constraints."""
    if variant in ("lp2", "sphlp2"):
        g = lowpass(g, 2.0)
    elif variant == "lp4":
        g = lowpass(g, 4.0)
    g = g.float()
    rms = g.square().mean().sqrt()
    scale = x.float().square().mean().sqrt().clamp_min(1e-3)
    delta = torch.zeros_like(g) if rms <= 1e-12 else -eta * scale * g / (rms + 1e-8)
    out = x.float() + delta
    if variant in ("sphere", "sphlp2"):
        out = out * (x.float().norm() / out.norm())
    if not torch.isfinite(out).all():
        raise AlgorithmFailure("nonfinite_updated_latent")
    return out.to(x.dtype)


def dsg_renoise(clean: torch.Tensor, eps: torch.Tensor, g: torch.Tensor, a_next: torch.Tensor, s_next: torch.Tensor, gr: float) -> torch.Tensor:
    """DSG Eqs. 14–15 with the student's deterministic re-noise term as d_sample."""
    d_sample = s_next * eps.float()
    r = d_sample.norm()
    gn = g.float().norm()
    d_star = -r * g.float() / gn if gn > 1e-12 else d_sample
    d_m = d_sample + gr * (d_star - d_sample)
    if r <= 1e-12 or d_m.norm() <= 1e-12:
        return a_next * clean.float() + d_sample  # degenerate sphere: plain step
    return a_next * clean.float() + r * d_m / d_m.norm()


# ---------- GPU backend ----------

class WallBackend(FreshBackend):
    def grad(self, row: dict[str, Any], x: torch.Tensor, t: int, model: Any) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.enable_grad():
            v = x.detach().requires_grad_(True)
            eps, e = self.forward(row, v, t, True, model)
            if not torch.isfinite(e):
                raise AlgorithmFailure("nonfinite_attention_energy")
            g = torch.autograd.grad(e, v)[0]
        if not torch.isfinite(g).all():
            raise AlgorithmFailure("nonfinite_guidance_gradient")
        return eps.detach(), g

    def nudged(self, row: dict[str, Any], x: torch.Tensor, t: int, p: dict[str, Any], model: Any, count: dict[str, int]) -> torch.Tensor:
        if t in p.get("steps", ()):
            for _ in range(2):
                x = constrained_update(x, self.grad(row, x, t, model)[1], p["eta"], p.get("variant", "none"))
                count["student_forwards"] += 1
                count["student_backwards"] += 1
        return x

    def student_step(self, row: dict[str, Any], x: torch.Tensor, t: int, model: Any, count: dict[str, int]) -> torch.Tensor:
        with torch.no_grad():
            x = self.step(x, self.forward(row, x, t, False, model)[0], t)
        count["student_forwards"] += 1
        return x

    def run_b(self, row: dict[str, Any], x: torch.Tensor, p: dict[str, Any], model: Any, count: dict[str, int]) -> torch.Tensor:
        for t in TIMES:
            x = self.student_step(row, self.nudged(row, x, t, p, model, count), t, model, count)
        return x

    def run_dsg(self, row: dict[str, Any], x: torch.Tensor, p: dict[str, Any], model: Any, count: dict[str, int]) -> torch.Tensor:
        a = self.scheduler.alphas_cumprod.sqrt().to(x.device).float()
        s = (1 - self.scheduler.alphas_cumprod).sqrt().to(x.device).float()
        for t in TIMES:
            if t < 225:
                x = self.student_step(row, x, t, model, count)
                continue
            eps, g = self.grad(row, x, t, model)
            count["student_forwards"] += 1
            count["student_backwards"] += 1
            clean = (x.float() - s[t] * eps.float()) / a[t]
            x = dsg_renoise(clean, eps, g, a[t - 225], s[t - 225], p["gr"]).to(x.dtype)
            if not torch.isfinite(x).all():
                raise AlgorithmFailure("nonfinite_dsg_state")
        return x

    def run_a(self, row: dict[str, Any], x: torch.Tensor, p: dict[str, Any], model: Any, count: dict[str, int]) -> torch.Tensor:
        if not p["teacher"]:
            return self.run_b(row, x, dict(p, variant="none"), model, count)
        x = self.nudged(row, x, 899, p, model, count)
        predict, objective, conditional, unconditional = self.functions(row)
        options = dict(conditional=conditional, unconditional=unconditional)
        with torch.no_grad():
            x, _ = advance(x, self.scheduler, predict, TEACHER_899_TO_449[:5], objective, **options)  # → 674
        x = self.nudged(row, x.to(torch.float16), 674, p, model, count)
        with torch.no_grad():
            x, _ = advance(x, self.scheduler, predict, TEACHER_899_TO_449[5:], objective, **options)  # → 449
        count["teacher_forwards"] = 2 * len(TEACHER_899_TO_449)
        x = x.to(torch.float16)
        for t in (449, 224):
            x = self.student_step(row, x, t, model, count)
        return x

    def generate_e23(self, row: dict[str, Any], seed: int, method: str) -> tuple[np.ndarray, dict[str, Any]]:
        if not self.text[row["prompt"], row["category"]]["tokens"]:
            raise AlgorithmFailure("token_invalid")
        p = parse(method)
        model = self.gad if p["student"] == "gad" else self.student
        noise = self.noise(seed)
        count = dict(student_forwards=0, student_backwards=0, teacher_forwards=0)
        _sync()
        start = time.perf_counter()
        final = dict(b=self.run_b, dsg=self.run_dsg, a=self.run_a)[p["family"]](row, noise, p, model, count)
        pixels = self.decode(final)
        _sync()
        self.validate_frozen()
        meta = dict(count, end_to_end_seconds=time.perf_counter() - start, valid=True,
                    initial_noise_sha256=hashlib.sha256(noise.cpu().numpy().tobytes()).hexdigest())
        return pixels, meta


# ---------- orchestration (backend-agnostic) ----------

def execute(root: Path, cfg: dict[str, Any], index: int, rows: list[dict[str, Any]], fingerprint: dict[str, Any], backend: Any,
            evaluate: Any, secondary: Any, stop: Callable[[], bool], seed: int, teacher: Store) -> dict[str, Any]:
    names = methods(cfg)
    store = Store(root / "student", dict(fingerprint, scope="student"))
    for method in names:
        gen = lambda row, s, guided, trace, m=method: backend.generate_e23(row, s, m)
        collect_units(store, rows, [seed], (method,), gen, evaluate, secondary, stop)
    validate_store(root / "student", store.fingerprint, rows, [seed], names)
    formal.check_teacher_pairing(store, teacher, rows, seed, names)
    result = dict(
        status="replicate_completed", replicate=index, methods=score(store, rows, seed, names, teacher, cfg),
        teacher=score(teacher, rows, seed, tuple(cfg["teacher_methods"]), teacher, cfg),
        row_ids=[r["image_id"] for r in rows], method_list=list(names),
    )
    Store(root, fingerprint).freeze("replicate-report", result)
    return result


def decide(reports: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
    names = methods(cfg)
    if not (len(reports) == 3 and all(r.get("status") == "replicate_completed" and all(r["methods"][m]["complete"] for m in names) for r in reports)):
        return dict(outcome="incomplete")
    summary, success = core.summarize(reports, names, cfg)
    boot = lambda a, b: paired_bootstrap(success(a), success(b), cfg["bootstrap_resamples"], cfg["bootstrap_seed"])

    def quality(m: str) -> bool:
        s = summary[m]
        return s["pooled_clip_ratio"] is not None and s["pooled_clip_ratio"] >= cfg["clip_ratio_minimum"] and s["kid_excess"] is not None and s["kid_excess"]["mean"] <= cfg["kid_allowance"]

    b = {}
    for m in names:
        p = parse(m)
        if not m.startswith("b_"):
            continue
        diff = boot(m, M1)
        strong = p["family"] == "dsg" or p["eta"] >= 0.09
        b[m] = dict(vs_m1=diff, quality=quality(m), breaks_wall=bool(strong and quality(m) and diff["difference"] >= cfg["wall_margin"] and diff["lower95"] > 0))
    winners = [m for m in b if b[m]["breaks_wall"]]
    chosen = max(winners, key=lambda m: (summary[m]["pooled_iou_050"], -SIMPLICITY[parse(m)["variant"]])) if winners else None
    oracle = summary["a_oracle_e120"]
    gate_a = bool(oracle["pooled_iou_050"] >= cfg["oracle_iou_minimum"] and quality("a_oracle_e120"))
    return dict(
        outcome=dict(b="wall_broken" if chosen else "wall_stands", a="oracle_passes" if gate_a else "oracle_fails"),
        selection=chosen, b=b, gate_a=gate_a,
        a=dict(repair_gain=boot("a_oracle_e120", "a_student_e120"), vs_teacher_steps_alone=boot("a_oracle_e120", "a_oracle_none"), oracle_quality=quality("a_oracle_e120")),
        gad=dict(b_none_e120_vs_m1=boot("gad_b_none_e120", "gad_m1_e060"), m1_vs_plain=boot("gad_m1_e060", "gad_plain")),
        summary=summary,
        scope="64 dev prompts × 3 seeds; hypotheses for Phase 2, not findings",
    )
