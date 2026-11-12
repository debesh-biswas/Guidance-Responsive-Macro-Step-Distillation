"""E26: no-training learnability checks for the E25 masked-B target.

Each oracle adds a perturbed version of M ⊙ d to the receiving sample's plain
student 674 state (shrunk, blurred, from another noise, or noise-averaged), then
the student finishes. Diagnostics: per-channel offset of d, noise consistency,
spectrum, decoded colour shift. Detector for evaluation only.
"""

from __future__ import annotations
import hashlib
import re
import time
from pathlib import Path
from typing import Any, Callable
import numpy as np
import torch
from guidance_benchmark.pixart.layout.guidance import AlgorithmFailure
from guidance_benchmark.pixart.layout.metrics import kid
from guidance_benchmark.pixart.layout.storage import Store
from guidance_benchmark.pixart.response.protocol import noise_seed
from guidance_benchmark.pixart.response.trajectory import advance
from guidance_benchmark.pixart.response_unet import core
from guidance_benchmark.pixart.response_unet.anchored import AnchoredBackend, masked_features, png, scene_score
from guidance_benchmark.pixart.response_unet.fresh import _sync, score
from guidance_benchmark.pixart.response_unet.oracle import WINDOW0
from guidance_benchmark.pixart.response_unet.wall import lowpass
from guidance_benchmark.pixart.student.controls import collect_units, key, validate_store
from guidance_benchmark.pixart.student_costate.core import paired_bootstrap
from guidance_benchmark.pixart.student_response import formal

UNIT = Path("experiments/E26-masked-b-learnability-checks")
M1 = "tdm_m1_s899-674-449_n2_e060"
CTL = "ctl_mask_e120"
METHODS = ("tdm_plain", M1, "b_mask", CTL, "mask_s050", "mask_s075", "mask_blur1", "mask_blur2", "mask_xnoise", "mask_avg4")
ORACLES = METHODS[4:]


def config() -> dict[str, Any]:
    return formal.load(UNIT / "config.json")


def parse(method: str) -> dict[str, Any]:
    if method in ("tdm_plain", M1):
        return dict(family="student")
    if method in ("b_mask", CTL):
        return dict(family="e25")
    if m := re.fullmatch(r"mask_s(\d+)", method):
        return dict(family="scale", scale=int(m[1]) / 100)
    if m := re.fullmatch(r"mask_blur(\d)", method):
        return dict(family="blur", sigma=float(m[1]))
    if method in ("mask_xnoise", "mask_avg4"):
        return dict(family=method[5:])
    raise ValueError("unregistered E26 method: " + method)


def other_seeds(row: dict[str, Any], own_base: int, dev_bases: list[int]) -> list[int]:
    """Per-row noises excluding the receiving sample's: next replicates in order, then two extras."""
    i = dev_bases.index(own_base)
    others = [dev_bases[(i + j) % len(dev_bases)] for j in range(1, len(dev_bases))]
    return [noise_seed("development", b, row) for b in others] + [noise_seed("e26_extra", k, row) for k in (1, 2)]


def masked_cosine(a: torch.Tensor, b: torch.Tensor, inside: torch.Tensor) -> float:
    x, y = (a.float() * inside).flatten(), (b.float() * inside).flatten()
    d = x.norm() * y.norm()
    return float(x @ y / d) if d > 0 else 0.0


def diagnostics(d: torch.Tensor, others: list[torch.Tensor], M: torch.Tensor, box: torch.Tensor) -> dict[str, Any]:
    """d, others: (1,C,H,W); M: (1,1,H,W) in [0,1]; box: (H,W) fraction mask."""
    inside_m = (M >= 0.5).float()
    in_box = (box > 0)[None, None].float()
    per_channel = lambda region: [float((d[0, c] * region[0, 0]).sum() / region.sum().clamp_min(1)) for c in range(d.shape[1])]
    md = M * d
    mean_other = torch.stack(others).mean(0)
    return dict(
        offset_box=per_channel(in_box), offset_M=per_channel(inside_m),
        cosine_other=[masked_cosine(d, o, inside_m) for o in others],
        explained_by_mean=float(1 - (M * (d - mean_other)).square().sum() / md.square().sum().clamp_min(1e-12)),
        spectrum={f"s{s}": float((M * lowpass(d, s)).square().sum() / md.square().sum().clamp_min(1e-12)) for s in (1, 2)},
    )


class LearnBackend(AnchoredBackend):
    own_base: int = 0
    dev_bases: list[int] = []

    def d_for(self, row: dict[str, Any], seed: int) -> torch.Tensor:
        """Window-0 (η 0.06) guided − unguided teacher state at 674, from noise `seed` (E24/E25 rule)."""
        k = (row["image_id"], seed, "d")
        if k not in self.extra_cache:
            z = self.noise(seed)
            predict, objective, conditional, unconditional = self.functions(row)
            options = dict(conditional=conditional, unconditional=unconditional)
            xg, _ = advance(z, self.scheduler, predict, WINDOW0, objective, WINDOW0, 0.06, **options)
            with torch.no_grad():
                xu, _ = advance(z, self.scheduler, predict, WINDOW0, objective, **options)
            d = xg.to(torch.float16).float() - xu.to(torch.float16).float()
            if not torch.isfinite(d).all():
                raise AlgorithmFailure("nonfinite_teacher_displacement")
            self.extra_cache[k] = dict(d=d)
        return self.extra_cache[k]["d"]

    def displacement(self, row: dict[str, Any], seed: int, z: torch.Tensor, box: list[float] | None = None) -> torch.Tensor:
        if box is not None:
            return super().displacement(row, seed, z, box)
        return self.d_for(row, seed)

    def run26(self, row: dict[str, Any], seed: int, method: str, count: dict[str, int], meta: dict[str, Any]) -> torch.Tensor:
        p = parse(method)
        R = self.region(row, seed)
        d = self.d_for(row, seed)
        if p["family"] == "scale":
            delta = p["scale"] * R["Mt"] * d
        elif p["family"] == "blur":
            delta = R["Mt"] * lowpass(d, p["sigma"])
        else:
            others = [self.d_for(row, s) for s in other_seeds(row, self.own_base, self.dev_bases)]
            if p["family"] == "xnoise":
                delta = R["Mt"] * others[0]
            else:
                delta = R["Mt"] * torch.stack(others).mean(0)
                meta.update(diagnostics(d, others, R["Mt"], R["box64"]))
        return self.finish(row, (R["xs674"].float() + delta).to(torch.float16), (674, 449, 224), count)

    def generate_e26(self, row: dict[str, Any], seed: int, method: str) -> tuple[np.ndarray, dict[str, Any]]:
        if not self.text[row["prompt"], row["category"]]["tokens"]:
            raise AlgorithmFailure("token_invalid")
        family = parse(method)["family"]
        if family == "student":
            return self.generate_e23(row, seed, method)
        if family == "e25":
            return self.generate_e25(row, seed, method)
        z = self.noise(seed)
        count, meta = dict(student_forwards=0, student_backwards=0, teacher_forwards=0), {}
        _sync()
        start = time.perf_counter()
        pixels = self.decode(self.run26(row, seed, method, count, meta))
        _sync()
        self.validate_frozen()
        meta.update(count, end_to_end_seconds=time.perf_counter() - start, valid=True,
                    initial_noise_sha256=hashlib.sha256(z.cpu().numpy().tobytes()).hexdigest())
        return pixels, meta


def colour_shift(image: np.ndarray, plain: np.ndarray, box: list[float]) -> dict[str, list[float]]:
    inside = np.zeros(image.shape[:2], bool)
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    inside[max(0, y0):y1, max(0, x0):x1] = True
    diff = image.astype(np.float32) - plain.astype(np.float32)
    return dict(inside=[float(v) for v in diff[inside].mean(0)], outside=[float(v) for v in diff[~inside].mean(0)] if (~inside).any() else [0.0] * 3)


def execute(root: Path, cfg: dict[str, Any], index: int, rows: list[dict[str, Any]], fingerprint: dict[str, Any], backend: Any,
            evaluate: Any, secondary: Any, stop: Callable[[], bool], seed: int, dev_bases: list[int], teacher: Store,
            featurize: Callable[[np.ndarray], np.ndarray]) -> dict[str, Any]:
    backend.own_base, backend.dev_bases = seed, list(dev_bases)
    store = Store(root / "student", dict(fingerprint, scope="student"))
    for method in METHODS:
        gen = lambda row, s, guided, trace, m=method: backend.generate_e26(row, s, m)
        collect_units(store, rows, [seed], (method,), gen, evaluate, secondary, stop)
    validate_store(root / "student", store.fingerprint, rows, [seed], METHODS)
    formal.check_teacher_pairing(store, teacher, rows, seed, METHODS)
    report = score(store, rows, seed, METHODS, teacher, cfg)
    ref, orig = masked_features(teacher, rows, seed, "reference", featurize), masked_features(teacher, rows, seed, "original", featurize)
    base = kid(orig, ref)
    for m in METHODS:
        mk = kid(masked_features(store, rows, seed, m, featurize), ref) - base
        S = [scene_score(png(store.path(key(seed, r, m), ".png")), png(store.path(key(seed, r, "tdm_plain"), ".png")),
                         backend.region(r, seed)["M"], r["box_xyxy_512"])["S"] for r in rows]
        report[m]["per_seed"][0].update(masked_kid_excess=mk, scene_S=float(np.mean(S)))
    samples, colour = [], []
    for r in rows:
        g = store.load(key(seed, r, "mask_avg4"), "generated") or {}
        if "offset_box" in g:
            samples.append({f: g[f] for f in ("offset_box", "offset_M", "cosine_other", "explained_by_mean", "spectrum")})
        colour.append(colour_shift(png(store.path(key(seed, r, "b_mask"), ".png")), png(store.path(key(seed, r, "tdm_plain"), ".png")), r["box_xyxy_512"]))
    result = dict(
        status="replicate_completed", replicate=index, methods=report, teacher=score(teacher, rows, seed, tuple(cfg["teacher_methods"]), teacher, cfg),
        samples=samples, colour_shift=colour, row_ids=[r["image_id"] for r in rows], method_list=list(METHODS),
    )
    Store(root, fingerprint).freeze("replicate-report", result)
    return result


def summarize_diagnostics(reports: list[dict[str, Any]]) -> dict[str, Any]:
    s = [x for r in reports for x in r["samples"]]
    out: dict[str, Any] = {}
    for f in ("offset_box", "offset_M"):
        a = np.array([x[f] for x in s])
        mean = a.mean(0)
        out[f] = dict(mean=mean.tolist(), std=a.std(0).tolist(), sign_agreement=(np.sign(a) == np.sign(mean)).mean(0).tolist())
    cos = np.array([x["cosine_other"] for x in s])
    out["cosine_other"] = dict(mean=float(cos.mean()), std=float(cos.std()), per_noise_mean=cos.mean(0).tolist())
    out["explained_by_mean"] = dict(mean=float(np.mean([x["explained_by_mean"] for x in s])), median=float(np.median([x["explained_by_mean"] for x in s])))
    out["spectrum"] = {k: float(np.mean([x["spectrum"][k] for x in s])) for k in ("s1", "s2")}
    c = [x for r in reports for x in r["colour_shift"]]
    out["colour_shift_rgb"] = {k: np.mean([x[k] for x in c], 0).tolist() for k in ("inside", "outside")}
    out["n_samples"] = len(s)
    return out


def decide(reports: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
    if not (len(reports) == 3 and all(r.get("status") == "replicate_completed" and all(r["methods"][m]["complete"] for m in METHODS) for r in reports)):
        return dict(outcome="incomplete")
    summary, success = core.summarize(reports, METHODS, cfg)
    boot = lambda a, b: paired_bootstrap(success(a), success(b), cfg["bootstrap_resamples"], cfg["bootstrap_seed"])
    for m in METHODS:
        summary[m]["masked_kid_excess"] = float(np.mean([r["methods"][m]["per_seed"][0]["masked_kid_excess"] for r in reports]))
        summary[m]["scene_S"] = float(np.mean([r["methods"][m]["per_seed"][0]["scene_S"] for r in reports]))

    def quality(m: str) -> bool:
        s = summary[m]
        return bool(s["pooled_clip_ratio"] is not None and s["pooled_clip_ratio"] >= cfg["clip_ratio_minimum"] and s["kid_excess"] is not None
                    and s["kid_excess"]["mean"] <= cfg["kid_allowance"] and s["masked_kid_excess"] <= cfg["masked_kid_allowance"])

    rows = {}
    for m in ORACLES + ("b_mask",):
        vm, vc, vb = boot(m, M1), boot(m, CTL), boot(m, "b_mask")
        nb = quality(m) and vm["upper95"] >= 0
        ac = vc["lower95"] > 0
        rows[m] = dict(quality=quality(m), not_below_m1=nb, above_control=ac, holds_good=nb and ac, vs_m1=vm, vs_control=vc, vs_b_mask=vb)
    good = lambda names: any(rows[n]["holds_good"] for n in names)
    learnable = good(("mask_s050", "mask_s075")) and good(("mask_blur1", "mask_blur2"))
    flags = dict(
        regression_learnable=learnable,
        state_dependent=learnable and not rows["mask_xnoise"]["above_control"] and not rows["mask_avg4"]["above_control"],
        noise_independent=any(rows[m]["quality"] and rows[m]["vs_b_mask"]["upper95"] >= 0 for m in ("mask_xnoise", "mask_avg4")),
        too_sharp_for_regression=not any(rows[m]["not_below_m1"] for m in ("mask_s050", "mask_s075", "mask_blur1", "mask_blur2")),
    )
    return dict(outcome=flags, oracles=rows, diagnostics=summarize_diagnostics(reports), summary=summary,
                scope="64 dev prompts × 3 seeds; oracles use the teacher and are diagnostics only; Stage 0 labels in E25 were assistant-assigned")
