"""E27: headroom of a stronger masked teacher target (oracles; no training).

Part 1: k nudges per window-0 teacher step (k = 2, 3), masked at the student's 674
state. Part 2: a second masked teacher displacement at 449, computed from the
corrected 674 state (E19's r* definition after the first correction).
"""

from __future__ import annotations
import hashlib
import time
from pathlib import Path
from typing import Any, Callable
import numpy as np
import torch
from guidance_benchmark.pixart.layout.guidance import AlgorithmFailure, nudge
from guidance_benchmark.pixart.layout.metrics import kid
from guidance_benchmark.pixart.layout.storage import Store
from guidance_benchmark.pixart.response.trajectory import advance
from guidance_benchmark.pixart.response_unet import core
from guidance_benchmark.pixart.response_unet.anchored import masked_features, png, scene_score
from guidance_benchmark.pixart.response_unet.fresh import _sync, score
from guidance_benchmark.pixart.response_unet.learnable import LearnBackend, colour_shift, masked_cosine, other_seeds
from guidance_benchmark.pixart.response_unet.oracle import WINDOW0, WINDOW1
from guidance_benchmark.pixart.response_unet.wall import lowpass
from guidance_benchmark.pixart.student.controls import collect_units, key, validate_store
from guidance_benchmark.pixart.student_costate.core import paired_bootstrap
from guidance_benchmark.pixart.student_response import formal

UNIT = Path("experiments/E27-stronger-masked-target-headroom")
M1 = "tdm_m1_s899-674-449_n2_e060"
CTL = "ctl_mask_e120"
PART1 = ("mask_k2", "mask_k3", "mask_k2_s075", "mask_k2_blur1", "mask_k2_avg4", "unmask_k2")
PART2 = ("mask2", "unmask2", "mask2_only")
METHODS = ("tdm_plain", M1, "b_mask", CTL, *PART1, *PART2)
SPEC = {
    "mask_k2": dict(k=2, scale=1.0, blur=0.0, avg=False, mask=True), "mask_k3": dict(k=3, scale=1.0, blur=0.0, avg=False, mask=True),
    "mask_k2_s075": dict(k=2, scale=0.75, blur=0.0, avg=False, mask=True), "mask_k2_blur1": dict(k=2, scale=1.0, blur=1.0, avg=False, mask=True),
    "mask_k2_avg4": dict(k=2, scale=1.0, blur=0.0, avg=True, mask=True), "unmask_k2": dict(k=2, scale=1.0, blur=0.0, avg=False, mask=False),
}


def config() -> dict[str, Any]:
    return formal.load(UNIT / "config.json")


def frac_outside(d: torch.Tensor, M: torch.Tensor) -> float:
    return float((d.square() * (M < 0.5)).sum() / d.square().sum().clamp_min(1e-12))


def rms(x: torch.Tensor) -> float:
    return float(x.float().square().mean().sqrt())


class HeadroomBackend(LearnBackend):
    def u674(self, row: dict[str, Any], seed: int) -> torch.Tensor:
        k = (row["image_id"], seed, "u674")
        if k not in self.extra_cache:
            predict, objective, conditional, unconditional = self.functions(row)
            with torch.no_grad():
                x, _ = advance(self.noise(seed), self.scheduler, predict, WINDOW0, objective, conditional=conditional, unconditional=unconditional)
            self.extra_cache[k] = dict(x=x.to(torch.float16))
        return self.extra_cache[k]["x"]

    def d_k(self, row: dict[str, Any], seed: int, k: int) -> torch.Tensor:
        """k nudges per window-0 teacher step (each recomputes the gradient), then the CFG step; minus unguided, at 674."""
        if k == 1:
            return self.d_for(row, seed)
        ck = (row["image_id"], seed, "dk", k)
        if ck not in self.extra_cache:
            predict, objective, _, _ = self.functions(row)
            x = self.noise(seed)
            for t in WINDOW0:
                for _ in range(k):
                    x, _ = nudge(x, lambda v, t=t: objective(v, t), 0.06)
                x, _ = self._step(predict, x, t)
            d = x.to(torch.float16).float() - self.u674(row, seed).float()
            if not torch.isfinite(d).all():
                raise AlgorithmFailure("nonfinite_teacher_displacement")
            self.extra_cache[ck] = dict(d=d)
        return self.extra_cache[ck]["d"]

    def d2_from(self, row: dict[str, Any], seed: int, state: torch.Tensor, tag: str) -> torch.Tensor:
        """Window-1 guided (one nudge per step, η 0.06) − unguided teacher at 449, from `state` at 674."""
        ck = (row["image_id"], seed, "d2", tag)
        if ck not in self.extra_cache:
            predict, objective, conditional, unconditional = self.functions(row)
            options = dict(conditional=conditional, unconditional=unconditional)
            g, _ = advance(state, self.scheduler, predict, WINDOW1, objective, WINDOW1, 0.06, **options)
            with torch.no_grad():
                u, _ = advance(state, self.scheduler, predict, WINDOW1, objective, **options)
            d = g.to(torch.float16).float() - u.to(torch.float16).float()
            if not torch.isfinite(d).all():
                raise AlgorithmFailure("nonfinite_teacher_displacement")
            self.extra_cache[ck] = dict(d=d)
        return self.extra_cache[ck]["d"]

    def run27(self, row: dict[str, Any], seed: int, method: str, count: dict[str, int], meta: dict[str, Any]) -> torch.Tensor:
        R = self.region(row, seed)
        M, xs = R["Mt"], R["xs674"].float()
        if method in SPEC:
            p = SPEC[method]
            if p["avg"]:
                d = torch.stack([self.d_k(row, s, 2) for s in other_seeds(row, self.own_base, self.dev_bases)]).mean(0)
            else:
                d = self.d_k(row, seed, p["k"])
            if p["blur"]:
                d = lowpass(d, p["blur"])
            delta = p["scale"] * (M * d if p["mask"] else d)
            if method == "mask_k3":
                d1 = self.d_k(row, seed, 1)
                Md1 = M * d1
                for kk in (2, 3):
                    dk = self.d_k(row, seed, kk)
                    meta[f"k{kk}"] = dict(rms_ratio=rms(M * dk) / max(rms(Md1), 1e-12), cosine=masked_cosine(M * dk, Md1, torch.ones_like(M)),
                                          frac_outside=frac_outside(dk, M))
                meta["k1_frac_outside"] = frac_outside(d1, M)
            return self.finish(row, (xs + delta).to(torch.float16), (674, 449, 224), count)
        d1 = self.d_k(row, seed, 1)
        if method == "mask2_only":
            state = R["xs674"]
            d2 = self.d2_from(row, seed, state, "uncorrected")
        else:
            state = (xs + M * d1).to(torch.float16)
            d2 = self.d2_from(row, seed, state, "corrected")
            if method == "mask2":
                meta.update(d2_rms_ratio=rms(M * d2) / max(rms(M * d1), 1e-12), d2_frac_outside=frac_outside(d2, M))
        x449 = self.student_step(row, state, 674, self.student, count).float()
        delta = d2 if method == "unmask2" else M * d2
        return self.finish(row, (x449 + delta).to(torch.float16), (449, 224), count)

    def generate_e27(self, row: dict[str, Any], seed: int, method: str) -> tuple[np.ndarray, dict[str, Any]]:
        if not self.text[row["prompt"], row["category"]]["tokens"]:
            raise AlgorithmFailure("token_invalid")
        if method in ("tdm_plain", M1):
            return self.generate_e23(row, seed, method)
        if method in ("b_mask", CTL):
            return self.generate_e25(row, seed, method)
        if method not in PART1 + PART2:
            raise ValueError("unregistered E27 method: " + method)
        z = self.noise(seed)
        count, meta = dict(student_forwards=0, student_backwards=0, teacher_forwards=0), {}
        _sync()
        start = time.perf_counter()
        pixels = self.decode(self.run27(row, seed, method, count, meta))
        _sync()
        self.validate_frozen()
        meta.update(count, end_to_end_seconds=time.perf_counter() - start, valid=True,
                    initial_noise_sha256=hashlib.sha256(z.cpu().numpy().tobytes()).hexdigest())
        return pixels, meta


def execute(root: Path, cfg: dict[str, Any], index: int, rows: list[dict[str, Any]], fingerprint: dict[str, Any], backend: Any,
            evaluate: Any, secondary: Any, stop: Callable[[], bool], seed: int, dev_bases: list[int], teacher: Store,
            featurize: Callable[[np.ndarray], np.ndarray]) -> dict[str, Any]:
    backend.own_base, backend.dev_bases = seed, list(dev_bases)
    store = Store(root / "student", dict(fingerprint, scope="student"))
    for method in METHODS:
        gen = lambda row, s, guided, trace, m=method: backend.generate_e27(row, s, m)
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
    samples, colour = [], {m: [] for m in ("mask_k2", "mask2", "b_mask")}
    for r in rows:
        a = store.load(key(seed, r, "mask_k3"), "generated") or {}
        b = store.load(key(seed, r, "mask2"), "generated") or {}
        if "k2" in a and "d2_rms_ratio" in b:
            samples.append(dict(k2=a["k2"], k3=a["k3"], k1_frac_outside=a["k1_frac_outside"], d2_rms_ratio=b["d2_rms_ratio"], d2_frac_outside=b["d2_frac_outside"]))
        plain = png(store.path(key(seed, r, "tdm_plain"), ".png"))
        for m in colour:
            colour[m].append(colour_shift(png(store.path(key(seed, r, m), ".png")), plain, r["box_xyxy_512"]))
    result = dict(status="replicate_completed", replicate=index, methods=report,
                  teacher=score(teacher, rows, seed, tuple(cfg["teacher_methods"]), teacher, cfg),
                  samples=samples, colour_shift=colour, row_ids=[r["image_id"] for r in rows], method_list=list(METHODS))
    Store(root, fingerprint).freeze("replicate-report", result)
    return result


def summarize_diagnostics(reports: list[dict[str, Any]]) -> dict[str, Any]:
    s = [x for r in reports for x in r["samples"]]
    mean = lambda vals: float(np.mean(vals)) if vals else None
    out: dict[str, Any] = {f"k{k}": {f: mean([x[f"k{k}"][f] for x in s]) for f in ("rms_ratio", "cosine", "frac_outside")} for k in (2, 3)}
    out.update(k1_frac_outside=mean([x["k1_frac_outside"] for x in s]), d2_rms_ratio=mean([x["d2_rms_ratio"] for x in s]),
               d2_frac_outside=mean([x["d2_frac_outside"] for x in s]), n_samples=len(s))
    out["colour_shift_rgb"] = {m: {side: np.mean([x[side] for r in reports for x in r["colour_shift"][m]], 0).tolist() for side in ("inside", "outside")}
                               for m in ("mask_k2", "mask2", "b_mask")}
    return out


def decide(reports: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
    if not (len(reports) == 3 and all(r.get("status") == "replicate_completed" and all(r["methods"][m]["complete"] for m in METHODS) for r in reports)):
        return dict(outcome="incomplete")
    summary, success = core.summarize(reports, METHODS, cfg)
    boot = lambda a, b: paired_bootstrap(success(a), success(b), cfg["bootstrap_resamples"], cfg["bootstrap_seed"])
    for m in METHODS:
        summary[m]["masked_kid_excess"] = float(np.mean([r["methods"][m]["per_seed"][0]["masked_kid_excess"] for r in reports]))
        summary[m]["scene_S"] = float(np.mean([r["methods"][m]["per_seed"][0]["scene_S"] for r in reports]))

    def quality(m: str) -> dict[str, Any]:
        s = summary[m]
        checks = dict(clip=s["pooled_clip_ratio"] >= cfg["clip_ratio_minimum"], kid=s["kid_excess"]["mean"] <= cfg["kid_allowance"],
                      masked_kid=s["masked_kid_excess"] <= cfg["masked_kid_allowance"])
        return dict(passes=all(checks.values()), checks=checks,
                    margins=dict(clip=s["pooled_clip_ratio"] - cfg["clip_ratio_minimum"], kid=cfg["kid_allowance"] - s["kid_excess"]["mean"],
                                 masked_kid=cfg["masked_kid_allowance"] - s["masked_kid_excess"]))

    def outcome(m: str) -> dict[str, Any]:
        q, vb = quality(m), boot(m, "b_mask")
        gain = summary[m]["pooled_iou_050"] - summary[M1]["pooled_iou_050"]
        above_b = vb["lower95"] > 0
        if above_b and q["passes"] and gain >= cfg["headroom_over_m1"]:
            label = "headroom"
        elif above_b and not q["passes"]:
            label = "quality_limited"
        elif above_b:
            label = "no_headroom (above b_mask, < 10 over M1)"
        else:
            label = "no_headroom"
        return dict(candidate=m, label=label, quality=q, vs_b_mask=vb, gain_over_m1=gain)

    part1_candidate = max(("mask_k2", "mask_k3"), key=lambda m: summary[m]["pooled_iou_050"])
    p1, p2 = outcome(part1_candidate), outcome("mask2")
    if p1["label"] == "headroom" and p2["label"] == "headroom":
        route = "two_correction_network" if boot("mask2", part1_candidate)["lower95"] > 0 else "one_point_target"
    elif p1["label"] == "headroom":
        route = "one_point_target"
    elif p2["label"] == "headroom":
        route = "two_correction_network"
    else:
        route = "ceiling_about_b_mask_no_training"
    comparisons = {m: dict(vs_m1=boot(m, M1), vs_b_mask=boot(m, "b_mask"), vs_control=boot(m, CTL), quality=quality(m)["passes"])
                   for m in METHODS if m not in ("tdm_plain", M1)}
    return dict(
        outcome=dict(part1=p1, part2=p2, route=route), comparisons=comparisons,
        robustness=dict(s075_clearly_above_m1=comparisons["mask_k2_s075"]["vs_m1"]["lower95"] > 0,
                        blur1_clearly_above_m1=comparisons["mask_k2_blur1"]["vs_m1"]["lower95"] > 0),
        diagnostics=summarize_diagnostics(reports), summary=summary,
        scope="64 dev prompts × 3 seeds; oracles use the teacher; two primaries without multiplicity correction",
    )
