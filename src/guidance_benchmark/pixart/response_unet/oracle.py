"""E24 Stages 0–1: stronger-teacher check and first-interval response oracles (no training).

All oracles use the real teacher at generation and are diagnostics, never methods.
A = low-frequency destination swap of the teacher's clean estimate; B = guided −
unguided teacher displacement added to the student's 674 state.
"""

from __future__ import annotations
import hashlib
import re
import time
from pathlib import Path
from typing import Any, Callable
import numpy as np
import torch
from guidance_benchmark.pixart.layout.guidance import AlgorithmFailure, sample_path
from guidance_benchmark.pixart.layout.storage import Store
from guidance_benchmark.pixart.response.trajectory import advance
from guidance_benchmark.pixart.response_unet import core
from guidance_benchmark.pixart.response_unet.fresh import _sync, score
from guidance_benchmark.pixart.response_unet.wall import WallBackend, lowpass
from guidance_benchmark.pixart.student.controls import collect_units, key, validate_store
from guidance_benchmark.pixart.student_costate.core import paired_bootstrap
from guidance_benchmark.pixart.student_response import formal

UNIT = Path("experiments/E24-first-interval-response-oracles")
M1 = "tdm_m1_s899-674-449_n2_e060"
WINDOW0 = (899, 854, 809, 764, 719)
WINDOW1 = (674, 629, 584, 539, 494)
DIAGNOSTICS = ("grad_cosine", "state_cosine", "state_rel_rms")


def config() -> dict[str, Any]:
    return formal.load(UNIT / "config.json")


def eta_tag(eta: float) -> str:
    return f"e{round(eta * 1000):03d}"


def methods(cfg: dict[str, Any]) -> tuple[str, ...]:
    s0 = [f"s0_teacher_n{n:02d}" for n in cfg["s0_nudges"]]
    a = [f"a_swap{at}_{eta_tag(e)}_s{s}" for at in (674, 449) for e in cfg["oracle_eta"] for s in cfg["lowpass_sigma"]]
    b = [f"b_add674_{eta_tag(e)}" for e in cfg["oracle_eta"]]
    return (*s0, *a, *b, "tdm_plain", M1)


def parse(method: str) -> dict[str, Any]:
    if m := re.fullmatch(r"s0_teacher_n(\d+)", method):
        n = int(m[1])
        if n % 5 or not 5 <= n <= 20:
            raise ValueError("Stage 0 nudge count must be a whole number of 5-step windows")
        return dict(family="s0", times=tuple(range(899, 899 - 45 * n, -45)))
    if m := re.fullmatch(r"a_swap(674|449)_e(\d+)_s(\d+)", method):
        return dict(family="a", at=int(m[1]), eta=int(m[2]) / 1000, sigma=float(m[3]))
    if m := re.fullmatch(r"b_add674_e(\d+)", method):
        return dict(family="b", eta=int(m[1]) / 1000)
    if method in ("tdm_plain", M1):
        return dict(family="student")
    raise ValueError("unregistered E24 method: " + method)


# ---------- pure tensor pieces ----------

def band_swap(student_clean: torch.Tensor, teacher_clean: torch.Tensor, sigma: float) -> torch.Tensor:
    """Teacher's low frequencies + student's high frequencies (float32)."""
    s = student_clean.float()
    return lowpass(teacher_clean.float(), sigma) + (s - lowpass(s, sigma))


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float().flatten(), b.float().flatten()
    d = a.norm() * b.norm()
    return float(a @ b / d) if d > 0 else 0.0


def rel_rms(a: torch.Tensor, ref: torch.Tensor) -> float:
    return float((a.float() - ref.float()).square().mean().sqrt() / ref.float().square().mean().sqrt().clamp_min(1e-12))


# ---------- GPU backend ----------

class OracleBackend(WallBackend):
    """Teacher trajectories are cached per (row, seed, η) and shared by every oracle method."""

    teacher_cache: dict[tuple[Any, ...], dict[str, torch.Tensor]]

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.teacher_cache = {}

    def coefficients(self, device: Any) -> tuple[torch.Tensor, torch.Tensor]:
        return self.scheduler.alphas_cumprod.sqrt().to(device).float(), (1 - self.scheduler.alphas_cumprod).sqrt().to(device).float()

    def teacher_clean(self, predict: Any, x: torch.Tensor, t: int) -> torch.Tensor:
        a, s = self.coefficients(x.device)
        with torch.no_grad():
            eps = predict(x, t).float()
        return (x.float() - s[t] * eps) / a[t]

    def teacher(self, row: dict[str, Any], seed: int, z: torch.Tensor, eta: float | None) -> dict[str, torch.Tensor]:
        """eta=None: unguided 674 state; else guided (window 0 then window 1) states and clean estimates."""
        cache = (row["image_id"], seed, eta)
        if cache in self.teacher_cache:
            return self.teacher_cache[cache]
        predict, objective, conditional, unconditional = self.functions(row)
        options = dict(conditional=conditional, unconditional=unconditional)
        if eta is None:
            with torch.no_grad():
                x674, _ = advance(z, self.scheduler, predict, WINDOW0, objective, **options)
            out = dict(x674=x674.to(torch.float16))
        else:
            x674, _ = advance(z, self.scheduler, predict, WINDOW0, objective, WINDOW0, eta, **options)
            x674 = x674.to(torch.float16)
            x449, _ = advance(x674, self.scheduler, predict, WINDOW1, objective, WINDOW1, eta, **options)
            x449 = x449.to(torch.float16)
            out = dict(x674=x674, c674=self.teacher_clean(predict, x674, 674), c449=self.teacher_clean(predict, x449, 449))
        for v in out.values():
            if not torch.isfinite(v).all():
                raise AlgorithmFailure("nonfinite_teacher_oracle_state")
        self.teacher_cache[cache] = out
        return out

    def student_parts(self, row: dict[str, Any], x: torch.Tensor, t: int) -> tuple[torch.Tensor, torch.Tensor]:
        a, s = self.coefficients(x.device)
        with torch.no_grad():
            eps = self.forward(row, x, t, False)[0].float()
        return eps, (x.float() - s[t] * eps) / a[t]

    def recompose(self, clean: torch.Tensor, eps: torch.Tensor, t_next: int) -> torch.Tensor:
        a, s = self.coefficients(clean.device)
        return (a[t_next] * clean + s[t_next] * eps).to(torch.float16)

    def finish(self, row: dict[str, Any], x: torch.Tensor, times: tuple[int, ...], count: dict[str, int]) -> torch.Tensor:
        for t in times:
            x = self.student_step(row, x, t, self.student, count)
        return x

    def run_s0(self, row: dict[str, Any], z: torch.Tensor, p: dict[str, Any], count: dict[str, int]) -> torch.Tensor:
        predict, objective, conditional, unconditional = self.functions(row)
        clean, meta = sample_path(z, self.scheduler, conditional, unconditional, objective, p["times"], 0.06)
        count["teacher_forwards"] = meta.get("forwards", 0) if isinstance(meta, dict) else 0
        return clean.to(torch.float16)

    def run_a(self, row: dict[str, Any], z: torch.Tensor, p: dict[str, Any], seed: int, count: dict[str, int]) -> torch.Tensor:
        T = self.teacher(row, seed, z, p["eta"])
        eps, clean = self.student_parts(row, z, 899)
        x = self.recompose(band_swap(clean, T["c674"], p["sigma"]), eps, 674)
        count["student_forwards"] += 1
        if p["at"] == 449:
            eps, clean = self.student_parts(row, x, 674)
            x = self.recompose(band_swap(clean, T["c449"], p["sigma"]), eps, 449)
            count["student_forwards"] += 1
            return self.finish(row, x, (449, 224), count)
        return self.finish(row, x, (674, 449, 224), count)

    def run_bo(self, row: dict[str, Any], z: torch.Tensor, p: dict[str, Any], seed: int, count: dict[str, int], diag: dict[str, float]) -> torch.Tensor:
        Tg, Tu = self.teacher(row, seed, z, p["eta"]), self.teacher(row, seed, z, None)
        xs = self.student_step(row, z, 899, self.student, count)
        diag.update(state_cosine=cosine(xs, Tu["x674"]), state_rel_rms=rel_rms(xs, Tu["x674"]))
        _, gs = self.grad(row, z, 899, self.student)
        _, objective, _, _ = self.functions(row)
        with torch.enable_grad():
            v = z.detach().requires_grad_(True)
            gt = torch.autograd.grad(objective(v, 899), v)[0]
        diag["grad_cosine"] = cosine(gs, gt)
        x = (xs.float() + Tg["x674"].float() - Tu["x674"].float()).to(torch.float16)
        return self.finish(row, x, (674, 449, 224), count)

    def generate_e24(self, row: dict[str, Any], seed: int, method: str) -> tuple[np.ndarray, dict[str, Any]]:
        if not self.text[row["prompt"], row["category"]]["tokens"]:
            raise AlgorithmFailure("token_invalid")
        p = parse(method)
        if p["family"] == "student":
            return self.generate_e23(row, seed, method)
        z = self.noise(seed)
        count, diag = dict(student_forwards=0, student_backwards=0, teacher_forwards=0), {}
        _sync()
        start = time.perf_counter()
        if p["family"] == "s0":
            final = self.run_s0(row, z, p, count)
        elif p["family"] == "a":
            final = self.run_a(row, z, p, seed, count)
        else:
            final = self.run_bo(row, z, p, seed, count, diag)
        pixels = self.decode(final)
        _sync()
        self.validate_frozen()
        meta = dict(count, **diag, end_to_end_seconds=time.perf_counter() - start, valid=True,
                    initial_noise_sha256=hashlib.sha256(z.cpu().numpy().tobytes()).hexdigest())
        return pixels, meta


# ---------- orchestration (backend-agnostic) ----------

def diagnostics(store: Store, rows: list[dict[str, Any]], seed: int, method: str) -> dict[str, Any]:
    values: dict[str, list[float]] = {d: [] for d in DIAGNOSTICS}
    for r in rows:
        meta = store.load(key(seed, r, method), "generated")
        if meta and meta.get("valid"):
            for d in DIAGNOSTICS:
                if d in meta:
                    values[d].append(float(meta[d]))
    return {d: dict(mean=float(np.mean(v)), std=float(np.std(v)), n=len(v)) if v else None for d, v in values.items()}


def execute(root: Path, cfg: dict[str, Any], index: int, rows: list[dict[str, Any]], fingerprint: dict[str, Any], backend: Any,
            evaluate: Any, secondary: Any, stop: Callable[[], bool], seed: int, teacher: Store) -> dict[str, Any]:
    names = methods(cfg)
    store = Store(root / "student", dict(fingerprint, scope="student"))
    for method in names:
        gen = lambda row, s, guided, trace, m=method: backend.generate_e24(row, s, m)
        collect_units(store, rows, [seed], (method,), gen, evaluate, secondary, stop)
    validate_store(root / "student", store.fingerprint, rows, [seed], names)
    formal.check_teacher_pairing(store, teacher, rows, seed, names)
    b = [m for m in names if parse(m)["family"] == "b"]
    result = dict(
        status="replicate_completed", replicate=index, methods=score(store, rows, seed, names, teacher, cfg),
        teacher=score(teacher, rows, seed, tuple(cfg["teacher_methods"]), teacher, cfg),
        diagnostics={m: diagnostics(store, rows, seed, m) for m in b},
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
    m1 = summary[M1]["pooled_iou_050"]

    def passes(m: str) -> bool:
        s = summary[m]
        return bool(s["pooled_iou_050"] >= m1 and s["pooled_clip_ratio"] is not None and s["pooled_clip_ratio"] >= cfg["clip_ratio_minimum"]
                    and s["kid_excess"] is not None and s["kid_excess"]["mean"] <= cfg["kid_allowance"])

    oracles = {m: dict(vs_m1=boot(m, M1), passes=passes(m)) for m in names if parse(m)["family"] in ("a", "b")}
    gate = {f: any(v["passes"] for m, v in oracles.items() if parse(m)["family"] == f) for f in ("a", "b")}
    teacher_guided = [r["teacher"]["original_guided"]["per_seed"][0]["iou_cutoffs"]["iou_0.50"]["rate"] for r in reports]
    diag = {m: {d: [r["diagnostics"][m][d] for r in reports] for d in DIAGNOSTICS} for m in reports[0]["diagnostics"]}
    return dict(
        outcome="stop_negative" if not any(gate.values()) else "oracle_passed", gates=gate, oracles=oracles,
        stage0={m: boot(m, M1) for m in names if parse(m)["family"] == "s0"},
        teacher_guided_reference=dict(per_replicate=teacher_guided, mean=float(np.mean(teacher_guided))),
        diagnostics=diag, summary=summary,
        scope="64 dev prompts × 3 seeds; oracles use the teacher and are diagnostics only",
    )
