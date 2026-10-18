"""Generate M2's infrastructure summary from committed job records; no model calls."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev
from typing import Any


def summarize(job: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    if job["status"] != "completed" or job["sampling"]["status"] != "completed":
        raise ValueError("completed run and sampling records required")
    accounting = job["scheduler_accounting"]
    planning = dict(
        job_id=job["job_id"],
        gpu=job["arms"]["gad"]["timing"]["gpu"],
        wallclock_seconds=accounting["wallclock_seconds"],
        gpu_hours=accounting["wallclock_seconds"] / 3600,
        latency={},
    )
    text = [
        "# M2 infrastructure smoke results",
        "",
        "STATUS: completed infrastructure smoke; no scientific quality claim.",
        "",
        f"Source: [job {job['job_id']}](jobs/{job['job_id']}.json), executed Git `{job['git_commit']}`.",
        f"Scheduler runtime: {accounting['wallclock_seconds']} seconds ({planning['gpu_hours']:.4f} GPU-hours); exit status {accounting['exit_status']}.",
        "",
        "| Condition | Iterations | Applied student / fake updates | Mean compute seconds/iteration | Peak allocated GiB |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm in ("gad", "tdm"):
        row = job["arms"][arm]
        t = row["timing"]
        text.append(
            f"|{arm}|{t['step']}|{row['student_applied_updates']} / {t['step'] - row['fake_skipped_steps']}|{t['mean_seconds_per_iteration']:.6f}|{row['peak_allocated_gib']:.6f}|"
        )
    text += [
        "",
        "Both arms used batch64, precomputed T5 embeddings off GPU,8-bit Adam and gradient checkpointing (fallback3). GAD attempts0/1/2 OOM and remain reported. Student/fake each have "
        + str(job["arms"]["gad"]["timing"]["parameters"]["unet"])
        + " parameters. Three FP16 student optimizer steps were skipped in each arm:20 iterations are17 applied student updates, not20. Compute timing excludes checkpoint writes.",
        "",
        "## Saved-image inference timing",
        "",
        "These are eight fixed selection prompts, one image at a time, from the successful A10080GB run. Values include the first image; std is across prompts (ddof=1), not uncertainty across independent training seeds. Denoising timing excludes tokenization, decoding and evaluation.",
        "",
        "| Generator | Mean denoising seconds/image | Sample std | Images |",
        "|---|---:|---:|---:|",
    ]
    for role in ("teacher", "gad", "tdm"):
        values = job["sampling"]["latency"][role]
        if len(values) != 8 or any(v <= 0 for v in values):
            raise ValueError("eight positive inference timings required")
        planning["latency"][role] = dict(
            mean_seconds=mean(values), sample_std_seconds=stdev(values), n=len(values)
        )
        text.append(f"|{role}|{mean(values):.6f}|{stdev(values):.6f}|{len(values)}|")
    text += [
        "",
        "Teacher:20 upstream900-axis steps, CFG4.5 (40 transformer forwards). Students:4 upstream steps, no inference CFG. These measurements do not establish quality, standard DPM-sampler compatibility or a matched-quality speedup. Future guidance backward-pass cost is unmeasured; budget with an explicit overhead assumption.",
        "",
        "## Artifacts and limitations",
        "",
        "- Successful root: `results/M2-pixart-gad-setup-tracker-fix/`;24 image tiles, three eight-tile grids and one combined comparison grid. All28 image hashes verified; final checkpoint-pointer targets exist for both arms.",
        "- Prior failed jobs8153591 (capacity guard) and8155029 (tracker initialization) remain in JOB_LOG and jobs/. No failures omitted.",
        "- Recoverable atomic two-model/two-optimizer/scaler/scheduler/RNG/batch checkpoints passed CPU round-trip/integrity tests. Actual CUDA interruption/resume and48GB-device fit were not tested; this success used an A10080GB.",
        "- FP16 skipped steps and nondeterministic attention warnings are disclosed. No image quality was judged from the twenty-iteration TDM output. No confirmation/test data was used.",
        "- External GAD source is pinned and unmodified; the TDM derivation licence gap remains disclosed. Source/config/split changes correctly reject old recovery; historical execution uses the recorded clean commit.",
        "",
        "Regenerate with the two-core guard and module `experiments.M2-pixart-gad-setup.summarize`. Planning JSON is derived from the same record. E10 requires a separate approved specification; this summary authorizes no model run.",
        "",
    ]
    return "\n".join(text), planning


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--directory", type=Path, default=Path(__file__).resolve().parent
    )
    args = parser.parse_args()
    source = args.directory / "jobs/8157531.json"
    markdown, planning = summarize(json.loads(source.read_text()))
    planning["source_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    (args.directory / "summary.md").write_text(markdown)
    (args.directory / "planning.json").write_text(
        json.dumps(planning, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
