"""E22: fresh-prompt confirmation of E19 and frozen-student optimization baselines.

M1 repeated student nudges, M2 noise optimization (ReNO-style, norm-projected
Adam), M3 refinement of the 449 correction from the E19 U-Net or from zero.
Amendment B adds a matched-cost control (best of N plain student samples by
student box energy) and M1 on the GAD student with the frozen TDM configuration.
All box energies use the student's own cross-attention; the detector is never
used for gradients or tuning. Teacher and students are never trained.
"""

from __future__ import annotations
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any, Callable
import numpy as np
import torch
from guidance_benchmark.core.io import _atomic_json
from guidance_benchmark.pixart.layout.guidance import AlgorithmFailure, Capture, box_mask, energy, nudge
from guidance_benchmark.pixart.layout.storage import Store
from guidance_benchmark.pixart.response_unet import core
from guidance_benchmark.pixart.response_unet.backend import LayoutBackend
from guidance_benchmark.pixart.student.controls import collect_units, report_units, validate_store
from guidance_benchmark.pixart.student_costate.core import paired_bootstrap, per_image_iou
from guidance_benchmark.pixart.student_response import formal

UNIT = Path("experiments/E22-fresh-prompts-and-student-optimization")
TIMES = (899, 674, 449, 224)
REFERENCE = ("tdm_plain", "tdm_scalar", "tdm_unet")
GAD_REFERENCE = ("gad_plain",)


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def config() -> dict[str, Any]:
    return formal.load(UNIT / "config.json")


# ---------- method names (pure) ----------

def m1_name(steps: list[int], n: int, eta: float, student: str = "tdm") -> str:
    return f"{student}_m1_s{'-'.join(map(str, steps))}_n{n}_e{round(eta * 1000):03d}"


def best_name(n: int) -> str:
    return f"tdm_best{n}"


def best_seed(seed: int, j: int) -> int:
    """Noise seed of best-of-N sample j; sample 0 is the row's paired noise."""
    if j == 0:
        return seed
    return int.from_bytes(hashlib.sha256(f"E22|best_of|{seed}|{j}".encode()).digest()[:8], "big") % 2**63


def m2_name(lr: float, k: int) -> str:
    return f"tdm_m2_lr{round(lr * 1000):03d}_k{k}"


def m3_name(start: str, step: float, k: int) -> str:
    return f"tdm_m3_{start}_s{round(step * 100):03d}_k{k}"


def parse(method: str) -> dict[str, Any]:
    if m := re.fullmatch(r"(tdm|gad)_m1_s([\d-]+)_n(\d+)_e(\d+)", method):
        return dict(family="m1", student=m[1], steps=[int(t) for t in m[2].split("-")], n=int(m[3]), eta=int(m[4]) / 1000)
    if m := re.fullmatch(r"tdm_best(\d+)", method):
        return dict(family="best", n=int(m[1]))
    if m := re.fullmatch(r"tdm_m2_lr(\d+)_k(\d+)", method):
        return dict(family="m2", lr=int(m[1]) / 1000, k=int(m[2]))
    if m := re.fullmatch(r"tdm_m3_(net|zero)_s(\d+)_k(\d+)", method):
        return dict(family="m3", start=m[1], step=int(m[2]) / 100, k=int(m[3]))
    if method in REFERENCE + GAD_REFERENCE:
        return dict(family="reference")
    raise ValueError("unregistered E22 method: " + method)


def run_key(method: str) -> str:
    """Methods sharing one optimization run (differ only in snapshot K)."""
    return re.sub(r"_k\d+$", "", method)


def tuning_methods(cfg: dict[str, Any]) -> tuple[str, ...]:
    m1 = [m1_name(s, n, e) for s in cfg["m1_steps"] for n in cfg["m1_repeats"] for e in cfg["m1_eta"]]
    m2 = [m2_name(lr, cfg["m2_tune_k"]) for lr in cfg["m2_lr"]]
    m3 = [m3_name(start, s, cfg["m3_tune_k"]) for start in ("net", "zero") for s in cfg["m3_step"]]
    return (*m2, *m3, *m1, *REFERENCE)  # optimization first: GPU-side failures surface early


def fresh_methods(cfg: dict[str, Any], selection: dict[str, Any]) -> tuple[str, ...]:
    ks = cfg["k_values"]
    m1 = selection["m1"]
    return (
        *[m2_name(selection["m2"]["lr"], k) for k in ks],
        *[m3_name("net", selection["m3_net"]["step"], k) for k in ks],
        *[m3_name("zero", selection["m3_zero"]["step"], k) for k in ks],
        m1_name(m1["steps"], m1["n"], m1["eta"]),
        *REFERENCE,
        # Amendment B (after the tuning selection was frozen; no tuning):
        best_name(cfg["best_of_n"]),
        m1_name(m1["steps"], m1["n"], m1["eta"], "gad"),
        *GAD_REFERENCE,
    )


# ---------- GPU backend ----------

class FreshBackend(LayoutBackend):
    """Adds M1/M2/M3 on the frozen TDM student; reference methods use E19's path."""

    snapshots: dict[tuple[Any, ...], dict[int, tuple[np.ndarray, dict[str, Any]]]]

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.snapshots = {}

    def noise(self, seed: int) -> torch.Tensor:
        return torch.randn((1, 4, 64, 64), device="cuda", dtype=torch.float16, generator=torch.Generator(device="cuda").manual_seed(seed))

    def forward(self, row: dict[str, Any], x: torch.Tensor, t: int, with_energy: bool, model: Any = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """One student forward (TDM unless `model`); with_energy also returns that student's box energy from the same pass."""
        model = self.student if model is None else model
        if not with_energy:
            return self.predict_with(model, row, x, t), None
        text = self.text[row["prompt"], row["category"]]
        with Capture(model, text["tokens"], text["mask"].cuda()) as captured:
            eps = self.predict_with(model, row, x, t)
            value = energy(captured.mass(), box_mask(row["box_xyxy_512"], device="cuda"))
        return eps, value

    def step(self, x: torch.Tensor, eps: torch.Tensor, t: int) -> torch.Tensor:
        """Differentiable student update; same arithmetic as `student_path`."""
        alpha = self.scheduler.alphas_cumprod.sqrt().to(x.device).to(x.dtype)
        sigma = (1 - self.scheduler.alphas_cumprod).sqrt().to(x.device).to(x.dtype)
        clean = (x - sigma[t] * eps) / alpha[t]
        if t < 225:
            return clean
        return self.scheduler.add_noise(clean, eps, torch.full((len(x),), t - 225, device=x.device, dtype=torch.long)).to(x.dtype)

    def decode(self, final: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            image = self.vae.decode(final.detach() / self.vae.config.scaling_factor, return_dict=False)[0]
        if not torch.isfinite(image).all():
            raise AlgorithmFailure("nonfinite_decoded_student")
        return ((image[0].float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()

    def m1(self, row: dict[str, Any], x: torch.Tensor, p: dict[str, Any]) -> tuple[torch.Tensor, dict[str, int]]:
        model = self.gad if p.get("student") == "gad" else self.student
        count = dict(student_forwards=0, student_backwards=0)
        for t in TIMES:
            if t in p["steps"]:
                for _ in range(p["n"]):
                    x, _ = nudge(x, lambda v: self.forward(row, v, t, True, model)[1], p["eta"])
                    count["student_forwards"] += 1
                    count["student_backwards"] += 1
            with torch.no_grad():
                x = self.step(x, self.forward(row, x, t, False, model)[0], t)
            count["student_forwards"] += 1
        return x, count

    def best_of(self, row: dict[str, Any], seed: int, n: int) -> tuple[torch.Tensor, dict[str, Any]]:
        """Matched-cost control: n plain TDM samples, keep the lowest box energy summed over the 4 student passes."""
        best, energies = None, []
        for j in range(n):
            x, total = self.noise(best_seed(seed, j)), 0.0
            with torch.no_grad():
                for t in TIMES:
                    eps, e = self.forward(row, x, t, True)
                    total += float(e)
                    x = self.step(x, eps, t)
            if not np.isfinite(total):
                raise AlgorithmFailure("nonfinite_student_energy")
            energies.append(total)
            if best is None or total < min(energies[:-1]):
                best = x
        return best, dict(student_forwards=4 * n, student_backwards=0, chosen=int(np.argmin(energies)), energies=energies)

    def optimize(self, row: dict[str, Any], seed: int, p: dict[str, Any], kmax: int, ks: list[int], start: float, predictor: Any, response_rms: float) -> dict[int, tuple[np.ndarray, dict[str, Any]]]:
        """M2 / M3 from one run; snapshot k is the image after k updates (timed cumulatively)."""
        noise = self.noise(seed)
        count = dict(student_forwards=0, student_backwards=0, teacher_forwards=0, teacher_backwards=0)
        out = {}
        if p["family"] == "m2":
            z0 = noise.float()
            variable = z0.clone()
            opt_state = torch.optim.Adam([variable.requires_grad_(True)], lr=p["lr"])
            norm0 = z0.norm()
            begin, times = (lambda v: v.half()), TIMES
        else:
            with torch.no_grad():
                state = self.step(noise, self.forward(row, noise, 899, False)[0], 899)
                count["student_forwards"] += 1
                if p["start"] == "net":
                    delta = self.first_nudge(row, state)
                    attention = self.attention_map(row, state)
                    count["teacher_forwards"] += 2
                    count["teacher_backwards"] += 1
                    c0 = predictor(state[0].float().cpu().numpy(), delta[0].float().cpu().numpy(), attention, row)
                else:
                    c0 = np.zeros((4, 64, 64), np.float32)
                endpoint = self.step(state, self.forward(row, state, 674, False)[0], 674)
                count["student_forwards"] += 1
            variable = torch.from_numpy(np.asarray(c0, np.float32)).unsqueeze(0).to(noise.device)
            begin, times = (lambda v: endpoint + v.half()), (449, 224)
        for k in range(kmax + 1):
            grad = k < kmax
            with torch.set_grad_enabled(grad):
                v = variable.detach().requires_grad_(grad) if p["family"] == "m3" else variable
                x, total = begin(v), 0.0
                for t in times:
                    eps, e = self.forward(row, x, t, grad)
                    if grad:
                        total = total + e
                    x = self.step(x, eps, t)
                    count["student_forwards"] += 1
            if k in ks:
                pixels = self.decode(x)
                _sync()
                out[k] = (pixels, dict(count, end_to_end_seconds=time.perf_counter() - start, k=k))
            if not grad:
                break
            if not torch.isfinite(total):
                raise AlgorithmFailure("nonfinite_student_energy")
            count["student_backwards"] += 1
            if p["family"] == "m2":
                opt_state.zero_grad()
                total.backward()
                opt_state.step()
                with torch.no_grad():
                    variable.mul_(norm0 / variable.norm())  # stay on the Gaussian shell (ReNO-style)
            else:
                g = torch.autograd.grad(total, v)[0].float()
                rms = g.square().mean().sqrt()
                if not torch.isfinite(g).all():
                    raise AlgorithmFailure("nonfinite_refinement_gradient")
                if rms > 1e-12:
                    variable = (v.detach() - p["step"] * response_rms * g / (rms + 1e-8)).detach()
        return out

    def generate_e22(self, row: dict[str, Any], seed: int, method: str, correct: Any, predictor: Any, response_rms: float, kmax: dict[str, int], ks: list[int]) -> tuple[np.ndarray, dict[str, Any]]:
        if not self.text[row["prompt"], row["category"]]["tokens"]:
            raise AlgorithmFailure("token_invalid")
        p = parse(method)
        noise_hash = hashlib.sha256(self.noise(seed).cpu().numpy().tobytes()).hexdigest()
        if p["family"] == "reference":
            pixels, meta, _ = self.run_method(row, seed, method, correct, {})
        elif p["family"] in ("m1", "best"):
            _sync()
            start = time.perf_counter()
            final, count = self.m1(row, self.noise(seed), p) if p["family"] == "m1" else self.best_of(row, seed, p["n"])
            pixels = self.decode(final)
            _sync()
            meta = dict(count, end_to_end_seconds=time.perf_counter() - start)
        else:
            cache = (row["image_id"], seed, run_key(method))
            if cache not in self.snapshots:
                # Methods are generated one at a time over all rows, so keep every row of
                # the current run (snapshots for its other K); drop other runs.
                for old in [c for c in self.snapshots if c[2] != cache[2]]:
                    del self.snapshots[old]
                _sync()
                self.snapshots[cache] = self.optimize(row, seed, p, kmax[run_key(method)], ks, time.perf_counter(), predictor, response_rms)
            pixels, meta = self.snapshots[cache][p["k"]]
            meta = dict(meta)
        self.validate_frozen()
        meta.update(valid=True, initial_noise_sha256=noise_hash)
        return pixels, meta


# ---------- orchestration (backend-agnostic) ----------

def k_plan(methods: tuple[str, ...]) -> tuple[dict[str, int], list[int]]:
    kmax: dict[str, int] = {}
    ks: set[int] = set()
    for m in methods:
        p = parse(m)
        if "k" in p:
            kmax[run_key(m)] = max(kmax.get(run_key(m), 0), p["k"])
            ks.add(p["k"])
    return kmax, sorted(ks)


def score(store: Store, rows: list[dict[str, Any]], seed: int, methods: tuple[str, ...], teacher: Store, cfg: dict[str, Any]) -> dict[str, Any]:
    """Per-method report (report_units' `methods` dict) plus IoU cutoffs and per-image IoU."""
    report = report_units(store, rows, [seed], methods, teacher)["methods"]
    for m in methods:
        record = report[m]["per_seed"][0]
        record["iou_cutoffs"] = formal.cutoff_rates(store, rows, seed, m, cfg["iou_cutoffs"])
        record["per_image_iou"] = per_image_iou(store, rows, seed, m)
    return report


def generate_all(root: Path, rows: list[dict[str, Any]], seed: int, methods: tuple[str, ...], fingerprint: dict[str, Any], backend: Any, evaluate: Any, secondary: Any, stop: Callable[[], bool], correct: Any, predictor: Any, response_rms: float) -> Store:
    kmax, ks = k_plan(methods)
    store = Store(root / "student", dict(fingerprint, scope="student"))
    for method in methods:
        gen = lambda row, s, guided, trace, m=method: backend.generate_e22(row, s, m, correct, predictor, response_rms, kmax, ks)
        collect_units(store, rows, [seed], (method,), gen, evaluate, secondary, stop)
        _atomic_json(dict(stage="methods", done=method), root / "progress.json")
    validate_store(root / "student", store.fingerprint, rows, [seed], methods)
    return store


def select(report: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """Registered tuning rule: best IoU≥0.50 among quality-passing configs; ties → cheaper."""

    def pick(names: list[str]) -> dict[str, Any]:
        rows = []
        for n in names:
            r = report[n]["per_seed"][0]
            ok = r.get("clip_ratio") is not None and r["clip_ratio"] >= cfg["clip_ratio_minimum"] and r.get("kid_excess") is not None and r["kid_excess"] <= cfg["kid_allowance"]
            rows.append((ok, r["iou_cutoffs"]["iou_0.50"]["rate"], -(r.get("generation_seconds_mean") or 0.0), n))
        passing = [x for x in rows if x[0]]
        best = max(passing or rows, key=lambda x: (x[1], x[2]))
        return dict(method=best[3], passes_quality=bool(passing), iou_050=best[1], candidates=[dict(method=x[3], passes_quality=x[0], iou_050=x[1]) for x in rows])

    names = tuning_methods(cfg)
    out = {}
    for family, test in (("m1", lambda p: p["family"] == "m1"), ("m2", lambda p: p["family"] == "m2"),
                         ("m3_net", lambda p: p["family"] == "m3" and p["start"] == "net"), ("m3_zero", lambda p: p["family"] == "m3" and p["start"] == "zero")):
        chosen = pick([n for n in names if test(parse(n))])
        chosen.update({k: v for k, v in parse(chosen["method"]).items() if k in ("steps", "n", "eta", "lr", "step")})
        out[family] = chosen
    return out


def decide(reports: list[dict[str, Any]], cfg: dict[str, Any], methods: tuple[str, ...]) -> dict[str, Any]:
    complete = len(reports) == 3 and all(r.get("status") == "replicate_completed" and all(r["methods"][m]["complete"] for m in methods) for r in reports)
    if not complete:
        return dict(outcome="incomplete", summary={})
    if len({tuple(r["row_ids"]) for r in reports}) != 1:
        raise ValueError("replicates must share fresh rows")
    summary, success = core.summarize(reports, methods, cfg)
    boot = lambda a, b: paired_bootstrap(success(a), success(b), cfg["bootstrap_resamples"], cfg["bootstrap_seed"])
    primary = boot("tdm_unet", "tdm_scalar")
    U = summary["tdm_unet"]
    gates = dict(
        above_scalar=primary["lower95"] > 0,
        clip_quality=U["pooled_clip_ratio"] is not None and U["pooled_clip_ratio"] >= cfg["clip_ratio_minimum"],
        kid_quality=U["kid_excess"] is not None and U["kid_excess"]["mean"] <= cfg["kid_allowance"],
    )
    warm = {}
    for m in methods:
        p = parse(m)
        if p["family"] == "m3" and p["start"] == "net":
            warm[f"k{p['k']}"] = boot(m, m.replace("_net_", "_zero_"))
    return dict(
        outcome="confirmed" if all(gates.values()) else "not_confirmed", gates=gates, primary=primary,
        unet_vs={m: boot("tdm_unet", m) for m in methods if parse(m)["family"] in ("m1", "m2", "m3", "best") and m.startswith("tdm_")},
        amendment_b={
            **{f"{m}_vs_{b}": boot(m, b) for m in methods if parse(m)["family"] == "m1" and m.startswith("tdm_") for b in methods if parse(b)["family"] == "best"},
            **{f"{m}_vs_gad_plain": boot(m, "gad_plain") for m in methods if parse(m)["family"] == "m1" and m.startswith("gad_") and "gad_plain" in methods},
        },
        warm_start=warm, summary=summary,
        pareto=sorted(((summary[m]["generation_seconds_mean"] or {}).get("mean"), summary[m]["pooled_iou_050"], m) for m in methods),
        scope="fresh prompts (256 STUDY1-pool rows); bootstrap resamples prompts; seeds shown as mean±std",
    )


def check_fresh_rows(rows: list[dict[str, Any]], seen: list[dict[str, Any]]) -> None:
    """Fresh rows must not overlap any PixArt row used before (train/dev/confirmation)."""
    ids = {r["image_id"] for r in rows}
    if len(ids) != len(rows) or ids & {r["image_id"] for r in seen}:
        raise ValueError("fresh rows overlap previously used PixArt rows")


def execute(
    root: Path, cfg: dict[str, Any], index: int, rows: list[dict[str, Any]], methods: tuple[str, ...], fingerprint: dict[str, Any],
    backend: Any, evaluate: Any, secondary: Any, stop: Callable[[], bool], seed: int, teacher: Store | None,
    alpha: float, model: Any, stats: dict[str, float], device: str,
) -> dict[str, Any]:
    """Tuning (teacher = E14 store, read only) or fresh (teacher store generated here)."""
    if teacher is None:
        teacher = Store(root / "teacher", dict(fingerprint, scope="teacher"))
        collect_units(teacher, rows, [seed], tuple(cfg["teacher_methods"]), backend.control, evaluate, secondary, stop)
        validate_store(root / "teacher", teacher.fingerprint, rows, [seed], tuple(cfg["teacher_methods"]))
    correct = core.make_corrector(alpha, {"tdm_unet": model}, stats, device)
    predictor = lambda s, d, a, row: core.predict(model, s, d, a, row, stats, True, device)
    store = generate_all(root, rows, seed, methods, fingerprint, backend, evaluate, secondary, stop, correct, predictor, stats["response"])
    formal.check_teacher_pairing(store, teacher, rows, seed, methods)
    backend.validate_frozen()
    student = score(store, rows, seed, methods, teacher, cfg)
    teacher_report = score(teacher, rows, seed, tuple(cfg["teacher_methods"]), teacher, cfg)
    result = dict(
        status="replicate_completed", replicate=index, methods=student, teacher=teacher_report, row_ids=[r["image_id"] for r in rows],
        alpha=alpha, response_rms=stats["response"], method_list=list(methods),
    )
    Store(root, fingerprint).freeze("replicate-report", result)
    return result
