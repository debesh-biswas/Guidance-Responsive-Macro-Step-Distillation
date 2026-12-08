"""M3 / E29 data: train2017 prompt pool and per-example student inputs + teacher targets.

M3 (first push): student state/clean estimate/nudges/attention at 674, edit region M,
target d = window-0 guided − unguided teacher at 674. E29 (second push): the same
student path corrected by a frozen first network, then d2 = window-1 guided − unguided
teacher from the corrected 674 state, measured at 449, with M recomputed at 449.
One atomic .npz per prompt; resumable.
"""

from __future__ import annotations
import hashlib
import io
import json
import random
import time
import zipfile
from pathlib import Path
from typing import Any, Callable
import numpy as np
import torch
from guidance_benchmark.pixart.annotations import POLICY, records
from guidance_benchmark.pixart.layout.guidance import AlgorithmFailure, Capture, box_mask
from guidance_benchmark.pixart.response.protocol import noise_seed
from guidance_benchmark.pixart.response.trajectory import advance
from guidance_benchmark.pixart.response_unet.anchored import edit_region
from guidance_benchmark.pixart.response_unet.headroom import HeadroomBackend
from guidance_benchmark.pixart.response_unet.oracle import WINDOW0, WINDOW1
from guidance_benchmark.pixart.student_response import formal

UNIT = Path("experiments/M3-first-push-training-data")
OUT = Path("results/M3-first-push-training-data")
OUT2 = Path("results/E29-second-push-network/data")
OUT45 = Path("results/E45-run-a-push/data")
OUT52 = Path("results/E52-sphere-runb-push/data")  # spherical-constraint teacher, steps 1-5 (gr 0.05): first-stage targets
OUT60 = Path("results/E60-shifted-window-students/data")  # shifted teacher windows B-E, all targets at 449 in one file
WINDOWS60 = {"B": 2, "C": 3, "D": 4, "E": 5}  # window name -> first teacher step (window = steps a..a+4)
TO449 = tuple(899 - 45 * (k - 1) for k in range(1, 11))  # teacher steps 1-10, ending at noise level 449
OUT53 = Path("results/E53-sphere-runa-push/data")  # spherical-constraint teacher, steps 6-10 (gr 0.10): run-A-style targets  # run-A (window 1) targets from the plain student's step-1 state
SOURCE = Path("data/coco2017-annotations")


def config() -> dict[str, Any]:
    return formal.load(UNIT / "config.json")


# ---------- pool (pure / CPU) ----------

def train_pool(n: int, source: Path = SOURCE) -> list[dict[str, Any]]:
    """First n eligible train2017 rows under the project rule; asserts no val2017 image."""
    load = lambda name: json.loads((source / name).read_text())
    with zipfile.ZipFile(source / "annotations_trainval2017.zip") as z:
        instances_train = json.load(io.TextIOWrapper(z.open("annotations/instances_train2017.json"), encoding="utf-8"))
    group = records(load("captions_val2017.json"), load("captions_train2017.json"), instances_train,
                    policy=dict(POLICY, selection_count=n, confirmation_count=1))
    rows = group["selection"][:n]
    val_images = {r["id"] for r in load("instances_val2017.json")["images"]}
    check_disjoint(rows, val_images)
    return rows


def check_disjoint(rows: list[dict[str, Any]], val_images: set[int]) -> None:
    if {r["image_id"] for r in rows} & val_images:
        raise ValueError("training pool overlaps val2017 images")
    if len({r["image_id"] for r in rows}) != len(rows):
        raise ValueError("duplicate pool images")


def iou(a: list[float], b: list[float]) -> float:
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def alternative_box(row: dict[str, Any], tries: int = 200, size: float = 512.0) -> list[float] | None:
    x0, y0, x1, y1 = row["box_xyxy_512"]
    w, h = x1 - x0, y1 - y0
    rng = random.Random(int(hashlib.sha256(f"M3|alt|{row['image_id']}".encode()).hexdigest()[:16], 16))
    for _ in range(tries):
        a, b = rng.uniform(0, size - w), rng.uniform(0, size - h)
        box = [a, b, a + w, b + h]
        if iou(box, row["box_xyxy_512"]) < 0.3:
            return box
    return None


def held_out(index: int, n: int, fraction: float = 0.1) -> bool:
    return index >= n - int(round(n * fraction))


def shard_indices(n: int, shard: int, shards: int = 6) -> list[int]:
    return [i for i in range(n) if i % shards == shard]


def student_replicate(index: int, shards: int = 6) -> int:
    return (index % shards) % 3


def ext_shard_indices(shard: int, start: int = 4096, end: int = 12288, shards: int = 12) -> list[int]:
    """E31 extension: prompt i in [start, end) with i mod 12 = shard (all share student (shard mod 6) mod 3)."""
    return [i for i in range(start, end) if i % shards == shard]


def e45_shard_indices(n: int, shard: int, shards: int = 12) -> list[int]:
    """E45: all pool prompts, prompt i in shard i mod 12 (student replicate (i mod 6) mod 3, as in E31)."""
    return [i for i in range(n) if i % shards == shard]


def no_first_push(row: dict[str, Any], inp: dict[str, torch.Tensor]) -> torch.Tensor:
    """E45: the plain student's step-1 state is used as is (zero first push)."""
    return torch.zeros_like(inp["x674"])


def ext_shard_replicate(shard: int) -> int:
    return (shard % 6) % 3


# ---------- GPU backend ----------

class PushDataBackend(HeadroomBackend):
    def attention64(self, row: dict[str, Any], x: torch.Tensor, t: int) -> np.ndarray:
        text = self.text[row["prompt"], row["category"]]
        with torch.no_grad(), Capture(self.student, text["tokens"], text["mask"].cuda()) as cap:
            self.predict_with(self.student, row, x, t)
            mass = cap.mass()
        grid = mass[0].float().reshape(32, 32).cpu().numpy()
        return np.repeat(np.repeat(grid, 2, 0), 2, 1)

    def _maps(self, row: dict[str, Any], x: torch.Tensor, t: int) -> dict[str, torch.Tensor]:
        att = self.attention64(row, x, t)
        box64 = box_mask(row["box_xyxy_512"], grid=64).reshape(64, 64).numpy()
        as4 = lambda a: torch.from_numpy(np.asarray(a, np.float32))[None, None].cuda()
        return dict(attention=as4(att), box=as4(box64), M=as4(edit_region(att, box64)))

    def inputs674(self, row: dict[str, Any], z: torch.Tensor) -> dict[str, torch.Tensor]:
        """Student-side inputs for the first push (identical at data build and generation)."""
        a, s = self.coefficients(z.device)
        with torch.no_grad():
            eps = self.forward(row, z, 899, False)[0]
            xs = self.step(z, eps, 899)
        clean = (z.float() - s[899] * eps.float()) / a[899]
        out = dict(xs=xs, x674=xs.float(), clean=clean, nudge899=self.grad(row, z, 899, self.student)[1].float(),
                   nudge674=self.grad(row, xs, 674, self.student)[1].float())
        out.update(self._maps(row, xs, 674))
        return out

    def inputs449(self, row: dict[str, Any], x449: torch.Tensor) -> dict[str, torch.Tensor]:
        a, s = self.coefficients(x449.device)
        with torch.no_grad():
            eps = self.forward(row, x449, 449, False)[0]
        out = dict(x449=x449.float(), clean=(x449.float() - s[449] * eps.float()) / a[449], nudge449=self.grad(row, x449, 449, self.student)[1].float())
        out.update(self._maps(row, x449, 449))
        return out

    def sphere_advance(self, row: dict[str, Any], x: torch.Tensor, window: tuple[int, ...], gr: float) -> torch.Tensor:
        """E52/E53: the E51 spherical-constraint teacher over `window` from x (gr = 0: unguided), ending at window[-1] - 45."""
        from guidance_benchmark.pixart.response_unet.wall import dsg_renoise

        _, objective, conditional, unconditional = self.functions(row)
        a = self.scheduler.alphas_cumprod.sqrt().to(x.device).float()
        s = (1 - self.scheduler.alphas_cumprod).sqrt().to(x.device).float()
        for t in window:
            g = None
            if gr > 0:
                with torch.enable_grad():
                    v = x.detach().requires_grad_(True)
                    g = torch.autograd.grad(objective(v, t), v)[0].float()
            with torch.no_grad():
                cond, _ = conditional(x, t, False)
                uncond = unconditional(x, t)
                eps = uncond + 4.5 * (cond - uncond)
                clean = (x - s[t].to(x.dtype) * eps) / a[t].to(x.dtype)
                if g is None:
                    x = self.scheduler.add_noise(clean, eps, torch.full((1,), t - 45, device=x.device, dtype=torch.long)).to(x.dtype)
                else:
                    x = dsg_renoise(clean, eps, g, a[t - 45], s[t - 45], gr).to(x.dtype)
        return x

    def teacher_pair(self, row: dict[str, Any], x: torch.Tensor, window: tuple[int, ...], unguided_key: tuple[Any, ...]) -> tuple[torch.Tensor, float, float]:
        """(guided − unguided) over `window` from x, plus teacher box energy of both endpoints.
        With `sphere_gr` set (E52/E53), both runs use the spherical-constraint teacher loop (gr and 0)."""
        predict, objective, conditional, unconditional = self.functions(row)
        gr = getattr(self, "sphere_gr", 0.0)
        if gr > 0:
            end = window[-1] - 45
            if unguided_key not in self.extra_cache:
                self.extra_cache[unguided_key] = dict(x=self.sphere_advance(row, x, window, 0.0).to(torch.float16))
            u = self.extra_cache[unguided_key]["x"]
            g = self.sphere_advance(row, x, window, gr).to(torch.float16)
            with torch.no_grad():
                eg, eu = float(objective(g, end)), float(objective(u, end))
            d = g.float() - u.float()
            if not torch.isfinite(d).all():
                raise AlgorithmFailure("nonfinite_teacher_displacement")
            return d, eg, eu
        options = dict(conditional=conditional, unconditional=unconditional)
        end = window[-1] - 45
        if unguided_key not in self.extra_cache:
            with torch.no_grad():
                u, _ = advance(x, self.scheduler, predict, window, objective, **options)
            self.extra_cache[unguided_key] = dict(x=u.to(torch.float16))
        u = self.extra_cache[unguided_key]["x"]
        g, _ = advance(x, self.scheduler, predict, window, objective, window, 0.06, **options)
        g = g.to(torch.float16)
        with torch.no_grad():
            eg, eu = float(objective(g, end)), float(objective(u, end))
        d = g.float() - u.float()
        if not torch.isfinite(d).all():
            raise AlgorithmFailure("nonfinite_teacher_displacement")
        return d, eg, eu

    def example(self, row: dict[str, Any], seed: int) -> dict[str, np.ndarray]:
        z = self.noise(seed)
        inp = self.inputs674(row, z)
        d, eg, eu = self.teacher_pair(row, z, WINDOW0, (row["image_id"], seed, "u674"))
        out = {k: f16(inp[k]) for k in ("x674", "clean")}
        out.update({k: f32(inp[k]) for k in ("nudge899", "nudge674")})  # ~1e-4 magnitudes: fp16 would round them
        out.update({k: f16(inp[k][0]) for k in ("attention", "box", "M")})
        return dict(out, d=f16(d), energy_guided=np.float32(eg), energy_unguided=np.float32(eu))

    def window_targets(self, row: dict[str, Any], z: torch.Tensor, windows: dict[str, int] = WINDOWS60) -> tuple[dict[str, tuple[torch.Tensor, float]], float]:
        """E60: one unguided teacher path from the noise through steps 1-10 (to 449), shared by every window; each window
        branches from it at its first step, nudges (0.06) before each of its 5 steps, and continues unguided to 449.
        Returns {window: (guided - unguided at 449, guided box energy)} and the unguided box energy."""
        predict, objective, conditional, unconditional = self.functions(row)
        options = dict(conditional=conditional, unconditional=unconditional)
        states, x = {}, z
        for t in TO449:
            states[t] = x
            x, _ = _no_grad_advance(x, self.scheduler, predict, (t,), objective, **options)
        u = x.to(torch.float16)
        out = {}
        for name, a in windows.items():
            times = TO449[a - 1:]
            g, _ = advance(states[times[0]], self.scheduler, predict, times, objective, times[:5], 0.06, **options)
            g = g.to(torch.float16)
            with torch.no_grad():
                eg = float(objective(g, 449))
            d = g.float() - u.float()
            if not torch.isfinite(d).all():
                raise AlgorithmFailure("nonfinite_teacher_displacement")
            out[name] = (d, eg)
        with torch.no_grad():
            eu = float(objective(u, 449))
        return out, eu

    def example60(self, row: dict[str, Any], seed: int) -> dict[str, np.ndarray]:
        """E60: network inputs after two plain student steps (as E45); one target per shifted window (d_B ... d_E)."""
        z = self.noise(seed)
        with torch.no_grad():
            xs = self.step(z, self.forward(row, z, 899, False)[0], 899).to(torch.float16)
            x449 = self.step(xs, self.forward(row, xs, 674, False)[0], 674)
        i449 = self.inputs449(row, x449)
        targets, eu = self.window_targets(row, z)
        out = {k: f16(i449[k]) for k in ("x449", "clean")}
        out["nudge449"] = f32(i449["nudge449"])
        out.update({k: f16(i449[k][0]) for k in ("attention", "box", "M")})
        for name, (d, eg) in targets.items():
            out["d_" + name] = f16(d)
            out["energy_guided_" + name] = np.float32(eg)
        return dict(out, energy_unguided=np.float32(eu))

    def example449(self, row: dict[str, Any], seed: int, first: Callable[[dict[str, Any], dict[str, torch.Tensor]], torch.Tensor]) -> dict[str, np.ndarray]:
        """E29: first-network-corrected 674 state → student step → d2 from the corrected state; M at 449."""
        z = self.noise(seed)
        inp = self.inputs674(row, z)
        xc = (inp["x674"] + first(row, inp)).to(torch.float16)
        with torch.no_grad():
            x449 = self.step(xc, self.forward(row, xc, 674, False)[0], 674)
        i449 = self.inputs449(row, x449)
        d2, eg, eu = self.teacher_pair(row, xc, WINDOW1, (row["image_id"], seed, tuple(row["box_xyxy_512"]), "u449"))
        out = {k: f16(i449[k]) for k in ("x449", "clean")}
        out["nudge449"] = f32(i449["nudge449"])
        out.update({k: f16(i449[k][0]) for k in ("attention", "box", "M")})
        return dict(out, d=f16(d2), energy_guided=np.float32(eg), energy_unguided=np.float32(eu))


def _no_grad_advance(*args: Any, **kwargs: Any) -> tuple[torch.Tensor, dict[str, Any]]:
    with torch.no_grad():
        return advance(*args, **kwargs)


def f32(v: Any) -> np.ndarray:
    a = v.detach().float().cpu().numpy() if torch.is_tensor(v) else np.asarray(v, np.float32)
    return (a[0] if a.ndim == 4 else a).astype(np.float32)


def f16(v: Any) -> np.ndarray:
    a = v.detach().float().cpu().numpy() if torch.is_tensor(v) else np.asarray(v)
    return (a[0] if a.ndim == 4 else a).astype(np.float16)


# ---------- orchestration ----------

def save_atomic(path: Path, arrays: dict[str, np.ndarray]) -> None:
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(buf.getvalue())
    tmp.replace(path)


def prompt_file(root: Path, index: int) -> Path:
    return root / "prompts" / f"{index:05d}.npz"


def stack(examples: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {k: np.stack([e[k] for e in examples]) for k in examples[0]}


def build(root: Path, indices: list[int], pool: list[dict[str, Any]], backend: Any, stop: Callable[[], bool],
          second: Callable[[dict[str, Any], torch.Tensor], torch.Tensor] | None = None, noises: tuple[int, ...] = (0, 1),
          make: Callable[[dict[str, Any], int], dict[str, np.ndarray]] | None = None) -> dict[str, Any]:
    """Per prompt: noises × {real, alternative} examples (+ T5 tokens once). `second` switches to E29 data."""
    (root / "prompts").mkdir(parents=True, exist_ok=True)
    timings = []
    for i in indices:
        path = prompt_file(root, i)
        if path.exists():
            continue
        if stop():
            raise InterruptedError("graceful stop: completed prompts are on disk")
        row = pool[i]
        alt = alternative_box(row)
        boxes = [(row["box_xyxy_512"], 0)] + ([(alt, 1)] if alt else [])
        start = time.perf_counter()
        ex, meta = [], []
        for k in noises:
            seed = noise_seed("m3_train", k, row)
            for box, is_alt in boxes:
                rb = dict(row, box_xyxy_512=box)
                e = make(rb, seed) if make is not None else backend.example(rb, seed) if second is None else backend.example449(rb, seed, second)
                ex.append(e)
                meta.append((k, is_alt, seed, *box))
        text = backend.text[row["prompt"], row["category"]]
        tokens = np.zeros(120, np.int8)
        tokens[list(text["tokens"])] = 1
        save_atomic(path, dict(stack(ex), meta=np.array(meta, np.float64), text=text["embeddings"][0].numpy().astype(np.float16),
                               text_mask=text["mask"][0].numpy().astype(np.int8), object_tokens=tokens, index=np.int64(i)))
        backend.extra_cache.clear()
        backend.teacher_cache.clear()
        backend.region_cache.clear()
        timings.append(time.perf_counter() - start)
    return dict(status="replicate_completed", prompts=len(indices), new_prompts=len(timings),
                seconds_per_prompt=float(np.mean(timings)) if timings else None)


def pilot_report(root: Path) -> dict[str, Any]:
    files = sorted((root / "prompts").glob("*.npz"))
    drops = {0: [], 1: []}
    nbytes, alts = 0, 0
    for f in files:
        nbytes += f.stat().st_size
        z = np.load(f)
        alts += int((z["meta"][:, 1] == 1).any())
        for m, eg, eu in zip(z["meta"], z["energy_guided"], z["energy_unguided"]):
            drops[int(m[1])].append(float(eu - eg))
    q = lambda v: dict(n=len(v), mean=float(np.mean(v)), q10=float(np.quantile(v, 0.1)), median=float(np.median(v)), q90=float(np.quantile(v, 0.9)),
                       frac_nonpositive=float(np.mean(np.array(v) <= 0))) if v else None
    return dict(prompts=len(files), bytes_per_prompt=nbytes / max(len(files), 1), alternative_fraction=alts / max(len(files), 1),
                energy_drop_real=q(drops[0]), energy_drop_alternative=q(drops[1]))
