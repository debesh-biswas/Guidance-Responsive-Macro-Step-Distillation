"""A8 offline manual review: copy saved PNGs, display saved detector outputs only."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Any

from guidance_benchmark.pixart import reassessment as m
from guidance_benchmark.pixart.annotations import digest


def gallery_cases(
    inventory: dict[str, Any], records: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Keep the complete frozen row order and identical four-way comparisons."""
    index = {r["key"]: r for r in records}
    if len(index) != len(records) or set(index) != {
        u["key"] for u in inventory["units"]
    }:
        raise ValueError(
            "manual review requires every requested saved record exactly once"
        )
    groups: dict[tuple[int, int], dict[str, Any]] = {}
    for unit in inventory["units"]:
        record = index[unit["key"]]
        if any(record[k] != unit[k] for k in unit):
            raise ValueError("saved score/input disagreement")
        if (
            unit["method"] not in m.METHODS
            or unit["key"] != f"{unit['seed']}/{unit['image_id']}/{unit['method']}"
        ):
            raise ValueError("unexpected method/key")
        key = (unit["seed"], unit["image_id"])
        if key not in groups:
            groups[key] = dict(
                seed=key[0],
                image_id=key[1],
                prompt=unit["prompt"],
                target=unit["target"],
                image_size=inventory["image_size"],
                images=[],
            )
        case = groups[key]
        if unit["prompt"] != case["prompt"] or unit["target"] != case["target"]:
            raise ValueError("comparison prompts/targets differ")
        case["images"].append(
            dict(
                method=unit["method"],
                source=unit["path"],
                file="images/" + unit["key"].replace("/", "-") + ".png",
                sha256=unit["image_sha256"],
                target_label=unit["target_label"],
                status=record["status"],
                detections=record["detections"],
                original_csr=record["original_csr"],
                **{k: record[k] for k in (*m.METRICS, "max_target_iou")},
            )
        )
    cases = list(groups.values())
    for i, case in enumerate(cases):
        if [r["method"] for r in case["images"]] != list(m.METHODS):
            raise ValueError("each comparison requires all four methods in fixed order")
        case["index"] = i + 1
    if len(cases) != len(inventory["seeds"]) * inventory["rows_per_seed"]:
        raise ValueError("manual review case count mismatch")
    return cases


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>E11 · all saved comparisons</title>
<style>
*{box-sizing:border-box}body{font:16px/1.5 system-ui,sans-serif;color:#202936;background:#fafaf8;margin:0;padding:24px}main{max-width:1600px;margin:auto}h1{font-size:27px;margin:0 0 8px}p{margin:8px 0}.note{color:#505965;max-width:1100px}.controls{display:flex;gap:14px;align-items:center;flex-wrap:wrap;padding:18px 0}button,select,input{font:inherit;padding:7px 10px;border:1px solid #abb3bb;border-radius:5px;background:white}button{cursor:pointer}button:disabled{opacity:.4;cursor:default}input[type=number]{width:85px}input[type=checkbox]{accent-color:#20764c}#prompt{font-size:23px;margin:4px 0 8px;min-height:35px}.meta{color:#5b6570;font-size:14px}#cards{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:16px;margin:18px 0}.card{background:white;border:1px solid #d5d9dc;border-radius:8px;padding:12px;min-width:0}.card h2{font-size:18px;margin:0 0 10px}.picture{position:relative;aspect-ratio:1;background:#eee}.picture img{display:block;width:100%;height:100%;object-fit:contain}.picture svg{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}.badges{font-size:14px;margin:9px 0 0}.pass{color:#17603a}.fail{color:#9a2b29}.score{font-size:14px;color:#45505d;border-top:1px solid #eee;margin-top:8px;padding-top:8px}.target-key{color:#c63130}.detector-key{color:#13814a}footer{font-size:14px;color:#56616d;border-top:1px solid #d5d9dc;padding-top:16px;margin-top:24px}a{color:#234b75}@media(max-width:900px){#cards{grid-template-columns:repeat(2,minmax(0,1fr))}}@media(max-width:550px){body{padding:14px}#cards{grid-template-columns:1fr}}
</style></head><body><main>
<h1>E11 · all saved comparisons</h1>
<p class="note">Official threshold remains IoU ≥0.50. IoU ≥0.30 and object-center placement are diagnostic comparisons for your review; no policy change has been adopted.</p>
<p class="note">Every saved development case is included in its original order, across all three seeds. Four methods share the same prompt, target and initial noise. These are teacher-based E11 outputs.</p>
<div class="controls"><button id="prev">← Previous</button><button id="next">Next →</button><label>Seed <select id="seed"><option value="all">All seeds</option></select></label><label>Case <input id="jump" type="number" min="1" value="1"></label><span id="count"></span><label><input id="boxes" type="checkbox"> Show saved detector boxes</label></div>
<p class="meta" id="meta"></p><h2 id="prompt"></h2>
<p class="meta"><span class="target-key">Red rectangle: actual target.</span> <span class="detector-key">Green rectangles (optional): saved correct-category detections with confidence ≥0.30.</span></p>
<div id="cards"></div>
<footer>IoU checks detected-box overlap with the target. Center placement checks whether the clipped detected-box center lies inside the target, including its boundary. It does not require the whole object to fit. Maximum IoU considers correct-category detections above the frozen confidence floor. Detected boxes are model estimates, not ground truth. Placement scores do not certify realism. Original images and original E11 results are preserved. Use ← / → keys to move through every case. No image generation or model inference is performed by this page.</footer>
<script>
const cases=__CASES__;
const $=id=>document.getElementById(id);
const names={unguided:'Unguided',scalar:'Scalar',learned:'Learned response',oracle:'Guided teacher (five nudges)'};
let position=0;
for(const seed of [...new Set(cases.map(c=>c.seed))]){const option=document.createElement('option');option.value=String(seed);option.textContent=String(seed);$('seed').append(option);}
function subset(){return cases.filter(c=>$('seed').value==='all'||String(c.seed)===$('seed').value);}
function rect(svg,box,color,size){const b=box.map(v=>Math.max(0,Math.min(size,v)));if(b[2]<=b[0]||b[3]<=b[1])return;const r=document.createElementNS('http://www.w3.org/2000/svg','rect');for(const [k,v] of Object.entries({x:b[0],y:b[1],width:b[2]-b[0],height:b[3]-b[1],fill:'none',stroke:color,'stroke-width':Math.max(1,size/180)}))r.setAttribute(k,String(v));svg.append(r);}
function badge(parent,label,pass){const p=document.createElement('div');p.className='badges '+(pass?'pass':'fail');p.textContent=label+' · '+(pass?'PASS':'FAIL');parent.append(p);}
function show(){const list=subset();position=Math.max(0,Math.min(position,list.length-1));const c=list[position];$('prev').disabled=position===0;$('next').disabled=position===list.length-1;$('jump').value=position+1;$('jump').max=list.length;$('count').textContent='of '+list.length+' cases';$('meta').textContent='Seed '+c.seed+' · image '+c.image_id+' · overall case '+c.index+' / '+cases.length;$('prompt').textContent=c.prompt;$('cards').replaceChildren();
for(const data of c.images){const card=document.createElement('article');card.className='card';const h=document.createElement('h2');h.textContent=names[data.method];card.append(h);const picture=document.createElement('div');picture.className='picture';const image=document.createElement('img');image.src=data.file;image.alt=names[data.method]+' — '+c.prompt;picture.append(image);const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');svg.setAttribute('viewBox','0 0 '+c.image_size+' '+c.image_size);if($('boxes').checked&&data.detections){data.detections.boxes.forEach((b,i)=>{if(data.detections.labels[i]===data.target_label&&data.detections.scores[i]>=.30)rect(svg,b,'#13814a',c.image_size);});}rect(svg,c.target,'#df302f',c.image_size);picture.append(svg);card.append(picture);badge(card,'Original IoU ≥0.50',data.original_csr);badge(card,'Diagnostic IoU ≥0.30',data.placement_iou_030);badge(card,'Diagnostic center inside',data.placement_center);const score=document.createElement('div');score.className='score';score.textContent='Maximum IoU: '+Number(data.max_target_iou).toFixed(4);card.append(score);$('cards').append(card);}}
$('prev').onclick=()=>{position--;show();};$('next').onclick=()=>{position++;show();};$('seed').onchange=()=>{position=0;show();};$('jump').onchange=()=>{position=Number($('jump').value)-1;show();};$('boxes').onchange=show;
document.addEventListener('keydown',e=>{if(['INPUT','SELECT','TEXTAREA'].includes(document.activeElement.tagName))return;if(e.key==='ArrowRight'&&position<subset().length-1){position++;show();}if(e.key==='ArrowLeft'&&position>0){position--;show();}});show();
</script></main></body></html>"""


def render_html(cases: list[dict[str, Any]]) -> str:
    # Prompts are untrusted strings. Keep them out of HTML parsing and script endings.
    encoded = (
        json.dumps(cases, allow_nan=False, ensure_ascii=True)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )
    return TEMPLATE.replace("__CASES__", encoded)


def build(root: Path, output: Path) -> dict[str, Any]:
    manifest = m.read(root / "manifest.json")
    for name, key in (
        ("inventory.json", "inventory_sha256"),
        ("report.json", "report_sha256"),
    ):
        if digest(root / name) != manifest[key]:
            raise ValueError("analysis report/inventory integrity mismatch")
    inventory = m.read(root / "inventory.json")
    m.validate_inventory(inventory)
    if (
        output.resolve() == root.resolve()
        or output.resolve() == Path(inventory["original_root"]).resolve()
        or Path(inventory["original_root"]).resolve() in output.resolve().parents
    ):
        raise ValueError("manual gallery must have a separate output directory")
    existing = output / "manifest.json"
    if existing.exists():
        old = m.read(existing)
        if (
            old["source_inventory_sha256"] != digest(root / "inventory.json")
            or old["source_report_sha256"] != digest(root / "report.json")
            or old["builder_sha256"] != digest(Path(__file__))
        ):
            raise ValueError("manual review source/builder mismatch")
        m.verify_files(
            {str(root / name): sha for name, sha in old["source_records"].items()}
        )
        m.verify_files({str(output / name): sha for name, sha in old["files"].items()})
        return old

    def forbidden(image: Any) -> dict[str, Any]:
        raise AssertionError("manual review must use existing scores, never inference")

    records = m.run_units(inventory, root, forbidden)
    if m.summarize(inventory, records) != m.read(root / "report.json"):
        raise ValueError("manual review report/record mismatch")
    cases = gallery_cases(inventory, records)
    output.mkdir(parents=True, exist_ok=True)
    files = {}
    sources = {}
    for case in cases:
        for image in case["images"]:
            destination = output / image["file"]
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                shutil.copyfile(image["source"], destination)
            if digest(destination) != image["sha256"]:
                raise ValueError("copied PNG differs from original")
            files[image["file"]] = image["sha256"]
            sources[image["file"]] = dict(path=image["source"], sha256=image["sha256"])
    page = output / "index.html"
    page.write_text(render_html(cases))
    files["index.html"] = digest(page)
    archive = output / "e11-manual-review.zip"
    # PNGs are already compressed; storing avoids needless desktop CPU work.
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED) as bundle:
        for name in sorted(files):
            bundle.write(output / name, name)
    files[archive.name] = digest(archive)
    result = dict(
        cases=len(cases),
        images=len(records),
        files=files,
        image_sources=sources,
        source_records={
            "scores/" + unit["key"] + suffix: digest(
                root / ("scores/" + unit["key"] + suffix)
            )
            for unit in inventory["units"]
            for suffix in (".json", ".commit.json")
        },
        source_inventory_sha256=digest(root / "inventory.json"),
        source_report_sha256=digest(root / "report.json"),
        builder_sha256=digest(Path(__file__)),
        created_at=m.now(),
        git_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        original_threshold_unchanged=True,
        model_calls=0,
        copied_original_pngs=True,
    )
    m._atomic_json(result, existing)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path("results/A8-e11-placement-reassessment/final")
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/A8-e11-placement-reassessment/review"),
    )
    args = parser.parse_args()
    build(args.root, args.output)


if __name__ == "__main__":
    main()
