"""E15 read-only source authentication, bounded CPU replay and atomic recovery."""

from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import platform
import re
import signal
import socket
import subprocess
import time
from typing import Any, Callable
import numpy as np
import torch
from guidance_benchmark.core.io import (
    _atomic_json,
    _atomic_npz,
    _atomic_text,
    file_sha256,
)
from guidance_benchmark.pixart.response.model import ResponseNet
from guidance_benchmark.pixart.response_diagnostic import evaluate_case

UNIT = Path("experiments/E15-response-mechanism-diagnostic")
E14 = Path("results/E14-student-response-training")
LOG = logging.getLogger("E15")


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


class Reader:
    """Only registered, checksum-verified source paths may be deserialized."""

    def __init__(self, root: Path, hashes: dict[str, str]) -> None:
        self.root = root.resolve()
        self.hashes = hashes

    def read(self, rel: str) -> Path:
        p = self.root / rel
        if (
            rel not in self.hashes
            or not p.resolve().is_relative_to(self.root)
            or ".." in Path(rel).parts
        ):
            raise ValueError("unregistered/unsafe source path: " + rel)
        if file_sha256(p) != self.hashes[rel]:
            raise ValueError("source integrity mismatch: " + rel)
        return p

    def json(self, rel: str) -> Any:
        return json.loads(self.read(rel).read_text())

    def payload(self, rel: str, kind: str) -> Any:
        path = self.read(rel)
        if kind == "npz":
            with np.load(path, allow_pickle=False) as z:
                return {k: z[k].copy() for k in z.files}
        if kind == "pt":
            return torch.load(path, map_location="cpu", weights_only=False)
        raise ValueError("unknown payload kind")

    def verify(self) -> None:
        for rel in self.hashes:
            self.read(rel)


class CaseStore:
    def __init__(self, root: Path, fingerprint: dict[str, Any]) -> None:
        self.root = root
        self.fp = fingerprint
        root.mkdir(parents=True, exist_ok=True)
        p = root / "fingerprint.json"
        if p.exists() and json.loads(p.read_text()) != fingerprint:
            raise ValueError("case fingerprint mismatch")
        if not p.exists():
            _atomic_json(fingerprint, p)

    def path(self, key: str, suffix: str) -> Path:
        if not re.fullmatch(r"[0-2]/[0-9]+", key):
            raise ValueError("unsafe case key")
        return self.root / (key + suffix)

    def read(self, key: str) -> dict[str, Any] | None:
        ptr = self.path(key, ".commit.json")
        if not ptr.exists():
            return None
        record = json.loads(ptr.read_text())
        if not isinstance(record, dict):
            raise ValueError("case pointer must be an object")
        if record.get("fingerprint") != self.fp or set(record.get("files", {})) != {
            ".json",
            ".npz",
        }:
            raise ValueError("case fingerprint/payload mismatch")
        for suffix, sha in record["files"].items():
            if file_sha256(self.path(key, suffix)) != sha:
                raise ValueError("case integrity mismatch")
        return json.loads(self.path(key, ".json").read_text())

    def write(
        self, key: str, value: dict[str, Any], arrays: dict[str, np.ndarray]
    ) -> None:
        _atomic_npz(self.path(key, ".npz"), **arrays)
        _atomic_json(value, self.path(key, ".json"))
        _atomic_json(
            dict(
                fingerprint=self.fp,
                files={s: file_sha256(self.path(key, s)) for s in (".npz", ".json")},
            ),
            self.path(key, ".commit.json"),
        )


def run_cases(
    items: list[dict[str, Any]],
    store: CaseStore,
    compute: Callable[..., Any],
    stop: Callable[[], bool] = lambda: False,
) -> list[dict[str, Any]]:
    records = []
    for item in items:
        if stop():
            raise InterruptedError("safe stop between committed cases")
        try:
            saved = store.read(item["key"])
        except (ValueError, OSError, KeyError, TypeError) as exc:
            failed = dict(
                status="failed",
                key=item["key"],
                replicate=item.get("replicate"),
                error_type=type(exc).__name__,
                error="committed output integrity: " + str(exc),
                recoverable=False,
            )
            _atomic_json(failed, store.path(item["key"], ".resume-error.json"))
            records.append(failed)
            LOG.error(json.dumps(dict(event="case_integrity", **failed)))
            continue
        if saved is None:
            try:
                value, arrays = compute(item)
                saved = dict(
                    value,
                    status="complete",
                    key=item["key"],
                    replicate=item.get("replicate"),
                )
            except (ValueError, OSError, RuntimeError, KeyError) as exc:
                saved = dict(
                    status="failed",
                    key=item["key"],
                    replicate=item.get("replicate"),
                    error_type=type(exc).__name__,
                    error=str(exc),
                    recoverable=isinstance(exc, OSError),
                )
                arrays = {}
            store.write(item["key"], saved, arrays)
        records.append(saved)
        LOG.info(
            json.dumps(dict(event="case", key=item["key"], status=saved["status"]))
        )
    return records


def preflight(source: Path) -> dict[str, Any]:
    hashes: dict[str, str] = {}

    def pin(rel: str, expected: str | None = None) -> Path:
        p = source / rel
        if not p.resolve().is_relative_to(source.resolve()):
            raise ValueError("input path escapes source root")
        h = file_sha256(p)
        if expected and h != expected:
            raise ValueError("preflight input hash mismatch: " + rel)
        hashes[rel] = h
        return p

    def js(rel: str, expected: str | None = None) -> Any:
        return json.loads(pin(rel, expected).read_text())

    config = js("experiments/E14-student-response-training/config.json")
    account = js(
        "experiments/E14-student-response-training/final-report/accounting.json"
    )
    js(
        "experiments/E14-student-response-training/final-report/aggregate-report.json",
        account["aggregate_report_sha256"],
    )
    data = js("experiments/E13-student-response-pilot/prompt-manifest.json")
    reps = []
    for i in range(3):
        base = str(E14 / f"replicate-{i}")
        fp = js(base + "/fingerprint.json")
        if fp["config"] != config or fp["data"] != data or fp["replicate"] != i:
            raise ValueError("E14 fingerprint mismatch")
        report = js(
            base + "/replicate-report.json", account["jobs"][str(i)]["report_sha256"]
        )
        if (
            report["status"] != "replicate_completed"
            or report["seeds"] != config["replicates"][i]
        ):
            raise ValueError("completed E14 seeds required")
        rows = [
            json.loads(line)
            for line in pin(
                base + "/data/development.jsonl", data["output_sha256"]["development"]
            )
            .read_text()
            .splitlines()
            if line.strip()
        ]
        if len(rows) != 64 or len({r["image_id"] for r in rows}) != 64:
            raise ValueError("all64 fixed rows required")

        def artifact(rel: str, kind: str) -> None:
            pointer = js(rel + ".commit.json")
            if pointer["kind"] != kind or pointer["fingerprint"] != fp:
                raise ValueError("saved artifact fingerprint mismatch")
            pin(rel + "." + kind, pointer["sha256"])

        cp = base + "/training/training/epoch-030"
        artifact(cp, "pt")
        seed = report["seeds"]["development_noise_seed"]
        items = []
        for j, row in enumerate(rows):
            pair = base + "/pairs/development/" + str(row["image_id"])
            artifact(pair, "npz")
            values = {}
            noise = set()
            for method in ("tdm_learned", "tdm_scalar"):
                prefix = base + f'/student/units/{seed}/{row["image_id"]}/{method}'
                gp = js(prefix + ".generated.commit.json")
                sp = js(prefix + ".scored.commit.json")
                if set(gp) != {".png", ".latent.npz", ".generated.json"} or set(sp) != {
                    ".generated.commit.json",
                    ".features.npz",
                    ".scored.json",
                }:
                    raise ValueError("complete E14 unit commits required")
                if (
                    hashes[prefix + ".generated.commit.json"]
                    != sp[".generated.commit.json"]
                ):
                    raise ValueError("saved commit chain mismatch")
                gen = js(prefix + ".generated.json", gp[".generated.json"])
                score = js(prefix + ".scored.json", sp[".scored.json"])
                if (
                    not gen["valid"]
                    or not score["valid"]
                    or gen["row"] != row
                    or gen["conditioning_row"] != row
                    or gen["method"] != method
                ):
                    raise ValueError("saved image identity mismatch")
                noise.add((gen["noise_seed"], gen["initial_noise_sha256"]))
                values[method] = dict(
                    mse=gen["response_mse"],
                    iou=score["max_target_iou"],
                    center=score["placement_center"],
                    noise_seed=gen["noise_seed"],
                    noise_sha=gen["initial_noise_sha256"],
                )
            if len(noise) != 1:
                raise ValueError("learned/scalar initial noise mismatch")
            items.append(
                dict(
                    key=f'{i}/{row["image_id"]}',
                    replicate=i,
                    row=row,
                    pair=pair + ".npz",
                    other_pair=base
                    + "/pairs/development/"
                    + str(rows[(j + 1) % 64]["image_id"])
                    + ".npz",
                    saved=values,
                )
            )
        reps.append(
            dict(
                index=i,
                seeds=report["seeds"],
                fingerprint=fp,
                checkpoint=cp + ".pt",
                config=dict(
                    unit="E14",
                    replicate=i,
                    adapter_seed=config["replicates"][i]["adapter_seed"],
                    **{
                        k: config[k]
                        for k in (
                            "channels",
                            "blocks",
                            "epochs",
                            "batch",
                            "lr",
                            "weight_decay",
                            "clip",
                        )
                    },
                ),
                alpha=report["scalar_alpha"],
                items=items,
            )
        )
    reader = Reader(source, hashes)
    reader.verify()
    return dict(
        unit="E15",
        replicates=reps,
        source_hashes=hashes,
        requested=192,
        conditions=["normal", "zero_delta", "shuffled_delta"],
        parameter_count=115236,
    )


def load_pair(reader: Reader, item: dict[str, Any]) -> dict[str, np.ndarray]:
    values = reader.payload(item["pair"], "npz")
    metadata = json.loads(values.pop("_metadata").tobytes())
    saved = item["saved"]["tdm_learned"]
    if (
        metadata["row"] != item["row"]
        or metadata["phase"] != "development"
        or metadata["seed"] != saved["noise_seed"]
        or metadata["initial_noise_sha256"] != saved["noise_sha"]
    ):
        raise ValueError("cached pair identity mismatch")
    required = ("state", "delta", "response", "unguided", "guided", "student449")
    if any(
        values[k].shape != (4, 64, 64) or not np.isfinite(values[k]).all()
        for k in required
    ):
        raise ValueError("finite64px cached pairs required")
    if not np.allclose(
        values["guided"] - values["unguided"], values["response"], atol=1e-4, rtol=1e-3
    ):
        raise ValueError("saved teacher response mismatch")
    return values


def load_predictor(reader: Reader, rep: dict[str, Any]) -> Callable[..., np.ndarray]:
    saved = reader.payload(rep["checkpoint"], "pt")
    if saved["epoch"] != 30 or saved["config"] != rep["config"]:
        raise ValueError("adapter checkpoint config/epoch mismatch")
    model = ResponseNet().eval().requires_grad_(False)
    model.load_state_dict(saved["model"], strict=True)
    if sum(p.numel() for p in model.parameters()) != 115236:
        raise ValueError("adapter parameter count mismatch")
    versions = [p._version for p in model.parameters()]

    def predict(state: np.ndarray, delta: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(np.concatenate((state, delta), axis=0)).unsqueeze(0)
        with torch.inference_mode():
            value = model(x)[0].numpy().copy()
        if versions != [p._version for p in model.parameters()] or any(
            p.requires_grad or p.grad is not None for p in model.parameters()
        ):
            raise ValueError("frozen adapter mutated")
        return value

    return predict


def execute(
    source: Path,
    manifest: dict[str, Any],
    output: Path,
    smoke: bool = False,
    stop: Callable[[], bool] = lambda: False,
) -> dict[str, Any]:
    from guidance_benchmark.pixart.response_diagnostic_report import summarize, render

    if (
        output.resolve().is_relative_to((source / E14).resolve())
        or output.resolve() == source.resolve()
    ):
        raise ValueError("output must be separate from E14 inputs")
    torch.use_deterministic_algorithms(True)
    if torch.get_num_threads() > 2 or torch.get_num_interop_threads() != 1:
        raise ValueError("two-core guard and one interop thread required")
    reader = Reader(source, manifest["source_hashes"])
    reader.verify()
    fingerprint = dict(
        unit="E15",
        input_manifest_sha256=__import__("hashlib")
        .sha256(json.dumps(manifest, sort_keys=True).encode())
        .hexdigest(),
        mode="smoke" if smoke else "formal",
        versions=dict(
            torch=torch.__version__,
            numpy=np.__version__,
            threads=torch.get_num_threads(),
            interop=torch.get_num_interop_threads(),
        ),
        code_sha256=file_sha256(Path(__file__)),
        metrics_sha256=file_sha256(Path(__file__).with_name("response_diagnostic.py")),
        report_sha256=file_sha256(
            Path(__file__).with_name("response_diagnostic_report.py")
        ),
    )
    store = CaseStore(output / "cases", fingerprint)
    records = []
    start = time.perf_counter()
    started = utc()
    for rep in manifest["replicates"][:1] if smoke else manifest["replicates"]:
        predict = load_predictor(reader, rep)

        def compute(item: dict[str, Any]) -> Any:
            at = time.perf_counter()
            pair = load_pair(reader, item)
            other = reader.payload(item["other_pair"], "npz")["delta"]
            result, arrays = evaluate_case(
                pair,
                other,
                rep["alpha"],
                item["row"]["box_xyxy_512"],
                predict,
                item["saved"]["tdm_learned"]["mse"],
            )
            return (
                dict(
                    result,
                    row=item["row"],
                    saved=item["saved"],
                    seconds=time.perf_counter() - at,
                ),
                arrays,
            )

        records.extend(
            run_cases(rep["items"][:1] if smoke else rep["items"], store, compute, stop)
        )
    reader.verify()
    report = summarize(records, 1 if smoke else 192)
    report.update(
        unit="E15",
        mode="smoke" if smoke else "formal",
        started_utc=started,
        ended_utc=utc(),
        seconds=time.perf_counter() - start,
        fingerprint=fingerprint,
        seeds=[r["seeds"] for r in manifest["replicates"]],
        versions=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            torch=torch.__version__,
        ),
        hardware=dict(
            host=socket.gethostname(),
            machine=platform.machine(),
            cpu_affinity=sorted(os.sched_getaffinity(0)),
            torch_threads=torch.get_num_threads(),
            interop_threads=torch.get_num_interop_threads(),
            gpu=None,
        ),
        job_id=os.environ.get("JOB_ID"),
        git_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        tracked_dirty=bool(
            subprocess.check_output(
                ["git", "status", "--porcelain", "--untracked-files=no"], text=True
            ).strip()
        ),
        original_inputs_unchanged=True,
        model="frozen E14 ResponseNet32x6",
        model_parameter_count=115236,
        training=False,
        image_generation=False,
    )
    _atomic_json(report, output / "report.json")
    _atomic_text(render(report), output / "report.md")
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("preflight", "smoke", "run"))
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--manifest", type=Path, default=UNIT / "input-manifest.json")
    p.add_argument("--expected-commit")
    a = p.parse_args()
    if a.action == "preflight":
        _atomic_json(preflight(a.source.resolve()), a.output)
        LOG.info("input manifest registered")
        return
    if a.action == "run":
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"], text=True
        ).strip()
        if not a.expected_commit or commit != a.expected_commit or dirty:
            raise ValueError("clean immutable registered commit required")
        if not os.environ.get("JOB_ID") or int(os.environ.get("NSLOTS", "0")) < 2:
            raise ValueError("formal replay requires SCC allocation")
    attempt = a.output / ("attempt-" + os.environ.get("JOB_ID", "smoke") + ".json")
    started = utc()
    metadata = dict(
        status="running",
        started_utc=started,
        job_id=os.environ.get("JOB_ID"),
        config=vars(a).copy(),
        git_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        host=socket.gethostname(),
        cores=torch.get_num_threads(),
        interop=torch.get_num_interop_threads(),
    )
    metadata["config"] = {
        k: str(v) if isinstance(v, Path) else v for k, v in metadata["config"].items()
    }
    _atomic_json(metadata, attempt)
    stopped = [False]
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1, signal.SIGUSR2):
        signal.signal(sig, lambda *_: stopped.__setitem__(0, True))
    deadline = time.monotonic() + 25 * 60
    try:
        manifest = json.loads(a.manifest.read_text())
        if a.action == "run" and preflight(a.source.resolve()) != manifest:
            raise ValueError(
                "registered manifest differs from authenticated E14 sources"
            )
        result = execute(
            a.source.resolve(),
            manifest,
            a.output,
            a.action == "smoke",
            lambda: stopped[0] or time.monotonic() > deadline,
        )
    except BaseException as exc:
        _atomic_json(
            dict(
                metadata,
                status="interrupted" if isinstance(exc, InterruptedError) else "failed",
                error_type=type(exc).__name__,
                error=str(exc),
                ended_utc=utc(),
            ),
            attempt,
        )
        raise
    _atomic_json(
        dict(
            metadata,
            status=result["status"],
            ended_utc=utc(),
            seconds=result["seconds"],
            completed=result["completed"],
        ),
        attempt,
    )
    LOG.info(
        json.dumps(
            {k: result[k] for k in ("status", "completed", "requested", "seconds")}
        )
    )
    if result["status"] != "complete":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
