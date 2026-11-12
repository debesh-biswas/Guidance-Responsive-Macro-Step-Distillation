"""E25: scene-anchored response-target oracles (Stages 0–1; diagnostics, no training).

Stage 0 validates an image scene score S (fidelity outside an attention+box edit
region M, and a flat/saturated fraction). Stage 1 oracles: masked / mean-removed
first-interval teacher displacement (1a, with a masked student-nudge control),
anchored teacher guidance (1b), box-contrastive displacement (1c), and
maximal-safe-strength selection (1d). The detector is used only for evaluation.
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
import torch.nn.functional as F
from guidance_benchmark.pixart.kid_check import mask_image
from guidance_benchmark.pixart.layout.guidance import AlgorithmFailure, Capture, box_mask, energy
from guidance_benchmark.pixart.layout.metrics import kid
from guidance_benchmark.pixart.layout.storage import Store
from guidance_benchmark.pixart.response.trajectory import SCHEDULE, advance
from guidance_benchmark.pixart.response_unet import core
from guidance_benchmark.pixart.response_unet.fresh import _sync, score
from guidance_benchmark.pixart.response_unet.oracle import WINDOW0, WINDOW1, OracleBackend
from guidance_benchmark.pixart.response_unet.wall import lowpass
from guidance_benchmark.pixart.student.controls import collect_units, key, validate_store
from guidance_benchmark.pixart.student_costate.core import paired_bootstrap
from guidance_benchmark.pixart.student_response import formal

UNIT = Path("experiments/E25-scene-anchored-response-oracles")
M1 = "tdm_m1_s899-674-449_n2_e060"
M1_899 = "tdm_m1_s899_n2_e060"
B = "b_add674_e060"
GOOD_ROWS, BAD_ROWS = (4, 5, 6, 12, 13, 15), (1, 3, 7, 8, 10, 11)
M1_DARK_ROWS = (0, 1, 8, 10)
WINDOWS = WINDOW0 + WINDOW1


def config() -> dict[str, Any]:
    return formal.load(UNIT / "config.json")


def tag(v: float, scale: int = 100) -> str:
    return f"{round(v * scale):03d}"


def methods(cfg: dict[str, Any], stage0_valid: bool) -> tuple[str, ...]:
    a = ["b_mask", "b_meanrm", "b_mask_meanrm"] + [f"ctl_mask_e{tag(e, 1000)}" for e in cfg["control_eta"]]
    anch = [f"anch_l{tag(l)}_t{tag(t)}_{kind}" for l in cfg["anchor_lambda"] for t in cfg["stop_tau"] for kind in ("teacher", "b674", "b449")]
    return ("tdm_plain", M1, M1_899, B, *a, *anch, "b_contrast", *(["b_safe"] if stage0_valid else []))


def parse(method: str) -> dict[str, Any]:
    if method in ("tdm_plain", M1, M1_899):
        return dict(family="student")
    if method == B:
        return dict(family="b", mask=False, meanrm=False)
    if m := re.fullmatch(r"b_(mask|meanrm|mask_meanrm)", method):
        return dict(family="b", mask="mask" in m[1], meanrm="meanrm" in m[1])
    if m := re.fullmatch(r"ctl_mask_e(\d+)", method):
        return dict(family="control", eta=int(m[1]) / 1000)
    if m := re.fullmatch(r"anch_l(\d+)_t(\d+)_(teacher|b674|b449)", method):
        return dict(family="anch", lam=int(m[1]) / 100, tau=int(m[2]) / 100, kind=m[3])
    if method == "b_contrast":
        return dict(family="contrast")
    if method == "b_safe":
        return dict(family="safe")
    raise ValueError("unregistered E25 method: " + method)


# ---------- pure pieces ----------

def edit_region(attention64: np.ndarray, box64: np.ndarray, threshold: float = 0.5, dilate: int = 4, soften: float = 2.0) -> np.ndarray:
    """M on the 64×64 latent grid in [0, 1]; box cells are always 1."""
    a = attention64 / max(float(attention64.max()), 1e-12)
    hard = torch.from_numpy(((a >= threshold) | (box64 > 0)).astype(np.float32))[None, None]
    hard = F.max_pool2d(hard, 2 * dilate + 1, stride=1, padding=dilate)
    soft = lowpass(hard, soften)[0, 0].numpy()
    return np.clip(np.maximum(soft, (box64 > 0).astype(np.float32)), 0, 1).astype(np.float32)


def other_tokens(tokens: tuple[int, ...], valid: list[int]) -> tuple[int, ...]:
    """Valid prompt tokens except object tokens and the last valid token (EOS)."""
    return tuple(i for i in valid[:-1] if i not in tokens)


def contrast_boxes(box: list[float], size: float = 512.0) -> list[list[float]]:
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    return [[size - x1, y0, size - x0, y1], [x0, size - y1, x1, size - y0], [size - x1, size - y1, size - x0, size - y0],
            [size / 2 - w / 2, size / 2 - h / 2, size / 2 + w / 2, size / 2 + h / 2]]


def _pool8(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    return img.reshape(h // 8, 8, w // 8, 8, -1).mean((1, 3))


def scene_score(image: np.ndarray, anchor: np.ndarray, region64: np.ndarray, box: list[float]) -> dict[str, float]:
    """S = 0.5·fidelity outside M + 0.5·(1 − flat/saturated fraction outside the box)."""
    img, anc = image.astype(np.float32), anchor.astype(np.float32)
    outside64 = region64 < 0.5
    diff = np.abs(_pool8(img) - _pool8(anc)).mean(-1)
    fidelity = 1.0 - (float(diff[outside64].mean()) / 255.0 if outside64.any() else 0.0)
    grey = torch.from_numpy(img.mean(-1))[None, None]
    mean = F.avg_pool2d(grey, 7, stride=1, padding=3, count_include_pad=False)
    sq = F.avg_pool2d(grey**2, 7, stride=1, padding=3, count_include_pad=False)
    std = (sq - mean**2).clamp_min(0).sqrt()[0, 0].numpy()
    saturated = (img >= 250).all(-1) | (img <= 5).all(-1)
    flat = (std < 3.0) | saturated
    outside_box = np.ones(flat.shape, bool)
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    outside_box[max(0, y0):y1, max(0, x0):x1] = False
    phi = float(flat[outside_box].mean()) if outside_box.any() else 0.0
    return dict(fidelity=fidelity, flat=phi, S=0.5 * fidelity + 0.5 * (1 - phi))


def auc(pos: list[float], neg: list[float]) -> float:
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return float(wins / (len(pos) * len(neg)))


# ---------- GPU backend ----------

class AnchoredBackend(OracleBackend):
    region_cache: dict[tuple[Any, ...], dict[str, Any]]
    extra_cache: dict[tuple[Any, ...], dict[str, torch.Tensor]]
    tau_s: float | None = None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.region_cache, self.extra_cache = {}, {}

    def teacher_cond(self, row: dict[str, Any], x: torch.Tensor, t: int) -> torch.Tensor:
        return self.predict_with(self.model, row, x, t)

    def region(self, row: dict[str, Any], seed: int) -> dict[str, Any]:
        k = (row["image_id"], seed)
        if k not in self.region_cache:
            z = self.noise(seed)
            xs = self.student_step(row, z, 899, self.student, dict(student_forwards=0))
            text = self.text[row["prompt"], row["category"]]
            with torch.no_grad(), Capture(self.student, text["tokens"], text["mask"].cuda()) as cap:
                self.predict_with(self.student, row, xs, 674)
                mass = cap.mass()
            grid = mass[0].float().reshape(32, 32).cpu().numpy()
            att64 = np.repeat(np.repeat(grid, 2, 0), 2, 1)
            box64 = box_mask(row["box_xyxy_512"], grid=64).reshape(64, 64).numpy()
            M = edit_region(att64, box64)
            self.region_cache[k] = dict(M=M, Mt=torch.from_numpy(M).cuda()[None, None], box64=torch.from_numpy(box64).cuda(), xs674=xs)
        return self.region_cache[k]

    def displacement(self, row: dict[str, Any], seed: int, z: torch.Tensor, box: list[float] | None = None) -> torch.Tensor:
        """Guided (window 0, η 0.06) − unguided teacher state at 674, for `box` (default: the row's)."""
        if box is None:
            return self.teacher(row, seed, z, 0.06)["x674"].float() - self.teacher(row, seed, z, None)["x674"].float()
        k = (row["image_id"], seed, "box", tuple(round(v, 3) for v in box))
        if k not in self.extra_cache:
            r2 = dict(row, box_xyxy_512=box)
            predict, objective, conditional, unconditional = self.functions(r2)
            x, _ = advance(z, self.scheduler, predict, WINDOW0, objective, WINDOW0, 0.06, conditional=conditional, unconditional=unconditional)
            self.extra_cache[k] = dict(x674=x.to(torch.float16))
        return self.extra_cache[k]["x674"].float() - self.teacher(row, seed, z, None)["x674"].float()

    def _texts(self, row: dict[str, Any]) -> tuple[tuple[int, ...], tuple[int, ...], torch.Tensor]:
        text = self.text[row["prompt"], row["category"]]
        mask = text["mask"].cuda()
        valid = [int(i) for i in mask[0].nonzero().flatten().tolist()]
        return tuple(text["tokens"]), other_tokens(tuple(text["tokens"]), valid), mask

    def _step(self, predict: Any, x: torch.Tensor, t: int) -> tuple[torch.Tensor, torch.Tensor]:
        a, s = self.coefficients(x.device)
        with torch.no_grad():
            eps = predict(x, t).float()
            clean = (x.float() - s[t] * eps) / a[t]
            if t - 45 < 0:
                return clean, clean
            nxt = self.scheduler.add_noise(clean, eps, torch.full((len(x),), t - 45, device=x.device, dtype=torch.long))
        return nxt.to(torch.float16), clean

    def twin(self, row: dict[str, Any], seed: int, z: torch.Tensor) -> dict[str, Any]:
        k = (row["image_id"], seed, "twin")
        if k in self.extra_cache:
            return self.extra_cache[k]
        tokens, other, mask = self._texts(row)
        predict = self.functions(row)[0]
        a, s = self.coefficients(z.device)
        out: dict[str, Any] = dict(c={}, other={})
        x = z.clone()
        for t in SCHEDULE:
            if t in (674, 449):
                out[f"x{t}"] = x.clone()
            if t == 449:
                break
            if t in WINDOWS:
                with torch.no_grad(), Capture(self.model, tokens, mask) as cap:
                    eps_c = self.teacher_cond(row, x, t).float()
                    if other:
                        cap.tokens = other
                        out["other"][t] = cap.mass().float()
                out["c"][t] = (x.float() - s[t] * eps_c) / a[t]
            x, _ = self._step(predict, x, t)
        self.extra_cache[k] = out
        return out

    def anchored(self, row: dict[str, Any], seed: int, z: torch.Tensor, lam: float, tau: float) -> dict[str, Any]:
        k = (row["image_id"], seed, "anch", lam, tau)
        if k in self.extra_cache:
            return self.extra_cache[k]
        tw = self.twin(row, seed, z)
        R = self.region(row, seed)
        outside = 1 - R["Mt"]
        tokens, other, mask = self._texts(row)
        box32 = box_mask(row["box_xyxy_512"], device="cuda")
        predict = self.functions(row)[0]
        a, s = self.coefficients(z.device)
        x, stopped, nudges, rec = z.clone(), False, 0, {}
        clean = x
        for t in SCHEDULE:
            if t in (674, 449):
                rec[f"x{t}"] = x.clone()
            if t in WINDOWS and not stopped:
                with torch.enable_grad():
                    v = x.detach().requires_grad_(True)
                    with Capture(self.model, tokens, mask) as cap:
                        eps_c = self.teacher_cond(row, v, t)
                        e_box = energy(cap.mass(), box32)
                        if other:
                            cap.tokens = other
                            a_other = cap.mass().float()
                    if float(e_box) < tau:
                        stopped = True
                    else:
                        c = (v.float() - s[t] * eps_c.float()) / a[t]
                        e_anchor = ((c - tw["c"][t]).square() * outside).mean() / tw["c"][t].square().mean().clamp_min(1e-12)
                        e_tok = (a_other - tw["other"][t]).abs().sum() / tw["other"][t].sum().clamp_min(1e-12) if other else 0.0
                        loss = e_box + lam * (e_anchor + e_tok)
                        if not torch.isfinite(loss):
                            raise AlgorithmFailure("nonfinite_anchored_objective")
                        g = torch.autograd.grad(loss, v)[0].float()
                        rms = g.square().mean().sqrt()
                        if rms > 1e-12:
                            x = (x.float() - 0.06 * x.float().square().mean().sqrt() * g / (rms + 1e-8)).to(torch.float16)
                            nudges += 1
            x, clean = self._step(predict, x, t)
        if not all(torch.isfinite(v).all() for v in rec.values()) or not torch.isfinite(clean).all():
            raise AlgorithmFailure("nonfinite_anchored_teacher")
        out = dict(rec, final=clean.to(torch.float16), nudges=nudges, stopped=stopped)
        self.extra_cache[k] = out
        return out

    def plain_pixels(self, row: dict[str, Any], seed: int) -> np.ndarray:
        R = self.region(row, seed)
        if "plain" not in R:
            R["plain"] = self.decode(self.finish(row, R["xs674"], (674, 449, 224), dict(student_forwards=0)))
        return R["plain"]

    def run(self, row: dict[str, Any], seed: int, method: str, z: torch.Tensor, count: dict[str, int], meta: dict[str, Any]) -> torch.Tensor | np.ndarray:
        p = parse(method)
        R = self.region(row, seed)
        xs = R["xs674"].float()
        if p["family"] == "b":
            d = self.displacement(row, seed, z)
            outside_box = (R["box64"] <= 0)[None, None].expand_as(d)
            mu = torch.stack([d[0, c][outside_box[0, c]].mean() for c in range(d.shape[1])]).view(1, -1, 1, 1)
            meta.update(d_energy_outside_M=float((d.square() * (R["Mt"] < 0.5)).sum() / d.square().sum().clamp_min(1e-12)), d_outside_box_mean=[float(v) for v in mu.flatten()])
            if p["meanrm"]:
                d = d - mu
            if p["mask"]:
                d = R["Mt"] * d
            return self.finish(row, (xs + d).to(torch.float16), (674, 449, 224), count)
        if p["family"] == "control":
            x = z
            for _ in range(2):
                _, g = self.grad(row, x, 899, self.student)
                gm = g.float() * R["Mt"]
                rms = gm.square().mean().sqrt()
                if rms > 1e-12:
                    x = (x.float() - p["eta"] * x.float().square().mean().sqrt() * gm / (rms + 1e-8)).to(torch.float16)
                count["student_forwards"] += 1
                count["student_backwards"] += 1
            return self.finish(row, x, (899, 674, 449, 224), count)
        if p["family"] == "anch":
            A = self.anchored(row, seed, z, p["lam"], p["tau"])
            tw = self.twin(row, seed, z)
            meta.update(anchor_nudges=A["nudges"], anchor_stopped=A["stopped"])
            if p["kind"] == "teacher":
                return A["final"]
            x = (xs + A["x674"].float() - tw["x674"].float()).to(torch.float16)
            if p["kind"] == "b674":
                return self.finish(row, x, (674, 449, 224), count)
            x = self.student_step(row, x, 674, self.student, count)
            x = (x.float() + A["x449"].float() - tw["x449"].float()).to(torch.float16)
            return self.finish(row, x, (449, 224), count)
        if p["family"] == "contrast":
            d = self.displacement(row, seed, z)
            others = torch.stack([self.displacement(row, seed, z, b) for b in contrast_boxes(row["box_xyxy_512"])]).mean(0)
            out = (R["Mt"] < 0.5).float()
            meta["outside_explained"] = float(1 - ((d - others).square() * out).sum() / (d.square() * out).sum().clamp_min(1e-12))
            return self.finish(row, (xs + d - others).to(torch.float16), (674, 449, 224), count)
        if p["family"] == "safe":
            d = self.displacement(row, seed, z)
            plain = self.plain_pixels(row, seed)
            chosen = None
            for scale in (1.0, 0.75, 0.5, 0.25):
                for masked in (False, True):
                    dd = scale * (R["Mt"] * d if masked else d)
                    pixels = self.decode(self.finish(row, (xs + dd).to(torch.float16), (674, 449, 224), count))
                    sc = scene_score(pixels, plain, R["M"], row["box_xyxy_512"])["S"]
                    if self.tau_s is not None and sc >= self.tau_s:
                        chosen = (pixels, scale, masked, sc)
                        break
                if chosen:
                    break
            if chosen is None:
                dd = 0.25 * R["Mt"] * d
                pixels = self.decode(self.finish(row, (xs + dd).to(torch.float16), (674, 449, 224), count))
                chosen = (pixels, 0.25, True, scene_score(pixels, plain, R["M"], row["box_xyxy_512"])["S"])
            meta.update(safe_scale=chosen[1], safe_masked=chosen[2], safe_S=chosen[3])
            return chosen[0]
        raise ValueError(method)

    def generate_e25(self, row: dict[str, Any], seed: int, method: str) -> tuple[np.ndarray, dict[str, Any]]:
        if not self.text[row["prompt"], row["category"]]["tokens"]:
            raise AlgorithmFailure("token_invalid")
        if method == M1_899:
            z = self.noise(seed)
            _sync()
            start = time.perf_counter()
            final, count = self.m1(row, z, dict(steps=[899], n=2, eta=0.06, student="tdm"))
            pixels = self.decode(final)
            _sync()
            return pixels, dict(count, end_to_end_seconds=time.perf_counter() - start, valid=True,
                                initial_noise_sha256=hashlib.sha256(z.cpu().numpy().tobytes()).hexdigest())
        if parse(method)["family"] == "student":
            return self.generate_e23(row, seed, method)
        z = self.noise(seed)
        count, meta = dict(student_forwards=0, student_backwards=0, teacher_forwards=0), {}
        _sync()
        start = time.perf_counter()
        out = self.run(row, seed, method, z, count, meta)
        pixels = out if isinstance(out, np.ndarray) else self.decode(out)
        _sync()
        self.validate_frozen()
        meta.update(count, end_to_end_seconds=time.perf_counter() - start, valid=True,
                    initial_noise_sha256=hashlib.sha256(z.cpu().numpy().tobytes()).hexdigest())
        return pixels, meta


# ---------- Stage 0 ----------

def png(path: Path) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(path).convert("RGB"))


def stage0(root: Path, backend: Any, rows: list[dict[str, Any]], seed: int, e24_student: Path, teacher_units: Path) -> dict[str, Any]:
    """Validate S on replicate-0 E24 images (rep-0 student for M); fix τ_S if valid."""
    S: dict[str, list[float]] = {B: [], M1: [], "original_guided": []}
    for r in rows:
        M = backend.region(r, seed)["M"]
        u = e24_student / str(r["image_id"])
        tu = teacher_units / str(r["image_id"])
        plain, orig = png(u / "tdm_plain.png"), png(tu / "original.png")
        S[B].append(scene_score(png(u / f"{B}.png"), plain, M, r["box_xyxy_512"])["S"])
        S[M1].append(scene_score(png(u / f"{M1}.png"), plain, M, r["box_xyxy_512"])["S"])
        S["original_guided"].append(scene_score(png(tu / "original_guided.png"), orig, M, r["box_xyxy_512"])["S"])
    a = auc([S[B][i] for i in GOOD_ROWS], [S[B][i] for i in BAD_ROWS])
    med = float(np.median(S[M1]))
    checks = dict(auc=a, auc_pass=a >= 0.85,
                  teacher_above_b=float(np.mean(S["original_guided"])) > float(np.mean(S[B])),
                  m1_dark_flagged=sum(S[M1][i] < med for i in M1_DARK_ROWS) >= 3)
    valid = bool(checks["auc_pass"] and checks["teacher_above_b"] and checks["m1_dark_flagged"])
    result = dict(status="stage0_completed", valid=valid, checks=checks, tau_S=float(np.percentile(S[M1], 25)) if valid else None,
                  means={k: float(np.mean(v)) for k, v in S.items()}, scores=S, row_ids=[r["image_id"] for r in rows])
    root.mkdir(parents=True, exist_ok=True)
    (root / "stage0.json").write_text(json.dumps(result, indent=2))
    return result


# ---------- Stage 1 orchestration ----------

def masked_features(store: Store, rows: list[dict[str, Any]], seed: int, method: str, featurize: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    out = []
    for r in rows:
        k = key(seed, r, method)
        s = store.load(k, "scored")
        masked, _ = mask_image(png(store.path(k, ".png")), r["box_xyxy_512"], s["detector_boxes_xyxy_512"], s["detector_labels"], s["detector_scores"], s["target_detector_label"])
        out.append(featurize(masked))
    return np.stack(out)


def execute(root: Path, cfg: dict[str, Any], index: int, rows: list[dict[str, Any]], fingerprint: dict[str, Any], backend: Any,
            evaluate: Any, secondary: Any, stop: Callable[[], bool], seed: int, teacher: Store, stage0_result: dict[str, Any],
            featurize: Callable[[np.ndarray], np.ndarray]) -> dict[str, Any]:
    backend.tau_s = stage0_result["tau_S"] if stage0_result["valid"] else None
    names = methods(cfg, stage0_result["valid"])
    store = Store(root / "student", dict(fingerprint, scope="student"))
    for method in names:
        gen = lambda row, s, guided, trace, m=method: backend.generate_e25(row, s, m)
        collect_units(store, rows, [seed], (method,), gen, evaluate, secondary, stop)
    validate_store(root / "student", store.fingerprint, rows, [seed], names)
    formal.check_teacher_pairing(store, teacher, rows, seed, names)
    report = score(store, rows, seed, names, teacher, cfg)
    ref, orig = masked_features(teacher, rows, seed, "reference", featurize), masked_features(teacher, rows, seed, "original", featurize)
    base = kid(orig, ref)
    scene: dict[str, Any] = {}
    for m in (*names, "original_guided"):
        src = teacher if m == "original_guided" else store
        mk = kid(masked_features(src, rows, seed, m, featurize), ref) - base
        vals = []
        for r in rows:
            M = backend.region(r, seed)["M"]
            teacher_finished = m == "original_guided" or (parse(m)["family"] == "anch" and m.endswith("_teacher"))
            anchor = png(teacher.path(key(seed, r, "original"), ".png")) if teacher_finished else png(store.path(key(seed, r, "tdm_plain"), ".png"))
            vals.append(scene_score(png(src.path(key(seed, r, m), ".png")), anchor, M, r["box_xyxy_512"])["S"])
        scene[m] = dict(masked_kid_excess=mk, scene_S=float(np.mean(vals)))
        if m in report:
            report[m]["per_seed"][0].update(masked_kid_excess=mk, scene_S=float(np.mean(vals)))
    diag: dict[str, dict[str, list[float]]] = {}
    for m in names:
        for r in rows:
            g = store.load(key(seed, r, m), "generated") or {}
            for f in ("d_energy_outside_M", "outside_explained", "anchor_nudges", "safe_scale"):
                if f in g:
                    diag.setdefault(m, {}).setdefault(f, []).append(float(g[f]))
    result = dict(
        status="replicate_completed", replicate=index, methods=report, teacher=score(teacher, rows, seed, tuple(cfg["teacher_methods"]), teacher, cfg),
        extra=scene, diagnostics={m: {f: float(np.mean(v)) for f, v in d.items()} for m, d in diag.items()},
        stage0_valid=stage0_result["valid"], row_ids=[r["image_id"] for r in rows], method_list=list(names),
    )
    Store(root, fingerprint).freeze("replicate-report", result)
    return result


def decide(reports: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
    if len(reports) != 3 or len({r["stage0_valid"] for r in reports}) != 1:
        return dict(outcome="incomplete")
    names = methods(cfg, reports[0]["stage0_valid"])
    if not all(r.get("status") == "replicate_completed" and all(r["methods"][m]["complete"] for m in names) for r in reports):
        return dict(outcome="incomplete")
    summary, success = core.summarize(reports, names, cfg)
    boot = lambda a, b: paired_bootstrap(success(a), success(b), cfg["bootstrap_resamples"], cfg["bootstrap_seed"])
    for m in names:
        summary[m]["masked_kid_excess"] = float(np.mean([r["extra"][m]["masked_kid_excess"] for r in reports]))
        summary[m]["scene_S"] = float(np.mean([r["extra"][m]["scene_S"] for r in reports]))
    controls = [m for m in names if parse(m)["family"] == "control"]
    control = max(controls, key=lambda m: summary[m]["pooled_iou_050"])
    oracles = {}
    for m in names:
        if parse(m)["family"] in ("student", "control") or m == B:
            continue
        s = summary[m]
        vs_control = boot(m, control)
        checks = dict(
            iou=s["pooled_iou_050"] >= cfg["iou_minimum"],
            clip=s["pooled_clip_ratio"] is not None and s["pooled_clip_ratio"] >= cfg["clip_ratio_minimum"],
            kid=s["kid_excess"] is not None and s["kid_excess"]["mean"] <= cfg["kid_allowance"],
            masked_kid=s["masked_kid_excess"] <= cfg["masked_kid_allowance"],
            beats_control=vs_control["lower95"] > 0,
        )
        oracles[m] = dict(passes=all(checks.values()), checks=checks, vs_control=vs_control, vs_m1=boot(m, M1))
    group = lambda f: [m for m in oracles if parse(m)["family"] == f]
    passed = {f: [m for m in group(f) if oracles[m]["passes"]] for f in ("b", "anch", "contrast", "safe")}
    quality_only_1a = [m for m in group("b") if not oracles[m]["passes"] and oracles[m]["checks"]["iou"] and oracles[m]["checks"]["beats_control"]]
    route = ("1a_target" if passed["b"] else "1b_target" if passed["anch"] else "1c_target" if passed["contrast"] else
             "safe_selection_only" if passed["safe"] else "stop_negative")
    return dict(
        outcome=route, passed=passed, quality_only_1a=quality_only_1a, control=control, oracles=oracles,
        references={m: dict(vs_m1=boot(m, M1)) for m in (B, M1_899, "tdm_plain")},
        teacher_guided_reference=dict(
            iou_050=float(np.mean([r["teacher"]["original_guided"]["per_seed"][0]["iou_cutoffs"]["iou_0.50"]["rate"] for r in reports])),
            masked_kid_excess=float(np.mean([r["extra"]["original_guided"]["masked_kid_excess"] for r in reports])),
            scene_S=float(np.mean([r["extra"]["original_guided"]["scene_S"] for r in reports]))),
        diagnostics={m: [r["diagnostics"].get(m) for r in reports] for m in names if any(m in r["diagnostics"] for r in reports)},
        summary=summary, scope="64 dev prompts × 3 seeds; oracles use the teacher and are diagnostics only",
    )
