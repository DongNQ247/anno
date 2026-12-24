"""Draw project labels against a ground-truth folder: visualize.py PROJECT TRUTH OUT [--ignore NAME ...]."""

import argparse
import html
import json
import os
import sys
from pathlib import Path
from urllib.parse import quote

import score

from anno import files
from anno.detect import load_image
from anno.geometry import Box, iou

NAME = {"tp": "correct", "fp": "wrong", "ign": "ignored", "miss": "missed"}

CSS = """
:root{--tp:#1fbf6b;--fp:#ff4d4d;--miss:#ffc21a;--ign:#8fb4ff}
*{box-sizing:border-box}body{margin:0;background:#17191c;color:#e8eaed;font:15px/1.5 system-ui,sans-serif}
a{color:#8fb4ff}
header{position:sticky;top:0;z-index:2;background:#17191c;border-bottom:1px solid #363b42;padding:12px 24px}
h1{font-size:18px;margin:0 0 2px}p{margin:0 0 8px;color:#aab1ba}
label,select{margin-right:16px;white-space:nowrap}
select{background:#24282d;color:inherit;border:1px solid #4a515a;padding:4px 8px;font:inherit}
.k{display:inline-block;width:12px;height:12px;border:3px solid;margin:0 5px -1px 2px}
main{max-width:1500px;margin:auto;padding:8px 24px 60px}article{padding:20px 0;border-bottom:1px solid #363b42}
article h2{font-size:15px;margin:0 0 8px;font-weight:600}article h2 span{font-weight:400;color:#aab1ba;margin-left:10px}
.full{position:relative;display:block}.full img{width:100%;display:block}
svg{position:absolute;inset:0;width:100%;height:100%}
rect{fill:none;stroke-width:2.5;vector-effect:non-scaling-stroke}
.tp{stroke:var(--tp);border-color:var(--tp)}.fp{stroke:var(--fp);border-color:var(--fp)}
.miss{stroke:var(--miss);border-color:var(--miss)}rect.miss{stroke-dasharray:6 4}
.ign{stroke:var(--ign);border-color:var(--ign)}
.crops{display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:12px;margin-top:12px}
figure{margin:0}figure div{position:relative}figure img{width:100%;display:block}
figcaption{font-size:13px;color:#c9ced5;margin-top:4px}
.hide-tp .tp,.hide-fp .fp,.hide-miss .miss,.hide-ign .ign{display:none}
.hide-tp header .tp,.hide-fp header .fp,.hide-miss header .miss,.hide-ign header .ign{display:inline-block}
"""
JS = """
const $=s=>[...document.querySelectorAll(s)],main=document.querySelector('main');
$('input').forEach(i=>i.onchange=()=>document.body.classList.toggle('hide-'+i.value,!i.checked));
function show(){const v=document.querySelector('#view').value,o=document.querySelector('#order').value;let n=0;
 const a=$('article');
 a.sort((x,y)=>o=='name'?x.id.localeCompare(y.id):y.dataset[o]-x.dataset[o]||x.id.localeCompare(y.id));
 a.forEach(e=>{const ok=v=='all'||(v=='none'?e.dataset.any==0:e.dataset[v]>0);e.hidden=!ok;n+=ok;main.append(e)});
 document.querySelector('#n').textContent=n+(n===1?' image':' images')}
$('select').forEach(s=>s.onchange=()=>{show();scrollTo(0,0)});show();
"""


def _rect(box: Box | list[float], kind: str) -> str:
    x0, y0, x1, y1 = box
    return f'<rect class="{kind}" x="{x0:.4f}" y="{y0:.4f}" width="{x1 - x0:.4f}" height="{y1 - y0:.4f}"/>'


def _url(path_str: str) -> str:
    return html.escape(quote(path_str, safe="/"), quote=True)


def _raw_entries(project: Path, image_name: str) -> list[tuple[float, Box, str]]:
    cache_path = project / "work/cache/datasets" / f"{image_name}.json"
    if not cache_path.is_file():
        return []
    entries = json.loads(cache_path.read_text(encoding="utf-8")).get("entries", {})
    out: list[tuple[float, Box, str]] = []
    for layout in entries.values():
        for phrase, dets in layout.items():
            for s, b in dets:
                out.append((float(s), (float(b[0]), float(b[1]), float(b[2]), float(b[3])), str(phrase)))
    return out


def _render_one(
    project: Path,
    truth: Path,
    out: Path,
    image_path: Path,
    project_classes: dict[int, str],
    truth_classes: dict[int, str],
    mapping: dict[int, int],
    ignore_ids: set[int],
) -> tuple[Path, int, int, list[tuple[str, Box, float | None, str, list[float]]]]:
    im = load_image(image_path)
    w, h = im.size
    label_name = f"{image_path.stem}.txt"
    pred_labels = score.read_labels(project / "datasets/labels" / label_name, im.size, project_classes)
    truth_labels = score.read_labels(truth / "labels" / label_name, im.size, truth_classes)
    ignore_boxes = [b for c, b in truth_labels if c in ignore_ids]
    raw = _raw_entries(project, image_path.name)
    rows: list[tuple[str, Box, float | None, str, list[float]]] = []
    for proj_id, name in project_classes.items():
        truth_id = mapping[proj_id]
        preds = [(1.0, b) for c, b in pred_labels if c == proj_id]
        truth_boxes = [b for c, b in truth_labels if c == truth_id]
        for kind, b in score.match_boxes(preds, truth_boxes, ignore_boxes):
            if kind == "miss":
                s, source = None, name
            else:
                match = max((r for r in raw if r[2] == name and iou(r[1], b) > 0.98), default=None)
                s = match[0] if match is not None else None
                source = match[2] if match is not None else name
            r = max(b[2] - b[0], b[3] - b[1], 60) * 0.9
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            crop_box = (cx - r, cy - r, cx + r, cy + r)
            idx = len(rows)
            crop = im.crop((round(crop_box[0]), round(crop_box[1]), round(crop_box[2]), round(crop_box[3])))
            crop.resize((260, 260)).save(out / f"crop/{image_path.stem}_{idx}.jpg", quality=85)
            rel = [(b[0] - crop_box[0]) / (2 * r), (b[1] - crop_box[1]) / (2 * r),
                   (b[2] - crop_box[0]) / (2 * r), (b[3] - crop_box[1]) / (2 * r)]
            rows.append((kind, b, s, source, rel))
    small = im.copy()
    small.thumbnail((1600, 1600))
    small.save(out / f"img/{image_path.stem}.jpg", quality=82)
    return image_path, w, h, rows


def build(project: Path, truth: Path, out: Path, ignore: list[str] | None = None) -> dict[str, int]:
    project_classes, truth_classes, mapping, ignore_ids = score.resolve_classes(project, truth, list(ignore or []))
    for d in ("img", "crop"):
        (out / d).mkdir(parents=True, exist_ok=True)
    labeled = [
        path for path in files.images(project / "datasets/images")
        if (project / "datasets/labels" / f"{path.stem}.txt").exists()
    ]
    data = [
        _render_one(project, truth, out, path, project_classes, truth_classes, mapping, ignore_ids)
        for path in labeled
    ]
    total = {k: sum(r[0] == k for *_, rows in data for r in rows) for k in NAME}
    arts = []
    for image_path, w, h, rows in data:
        stem = image_path.stem
        safe_stem = html.escape(stem)
        n = {k: sum(r[0] == k for r in rows) for k in NAME}
        note = ", ".join(f"{n[k]} {NAME[k]} {'box' if n[k] == 1 else 'boxes'}" for k in NAME if n[k]) or "No boxes"
        crops = ""
        for i, (kind, _b, s, source, rel) in enumerate(rows):
            text = NAME[kind].capitalize() + (f" · {s:.2f}" if s is not None else "")
            if source:
                text += f"<br>{html.escape(source)}"
            crops += (
                f'<figure class="{kind}"><div><img loading="lazy" src="{_url(f"crop/{stem}_{i}.jpg")}" alt="">'
                f'<svg viewBox="0 0 1 1">{_rect(rel, kind)}</svg></div><figcaption>{text}</figcaption></figure>'
            )
        href = _url(os.path.relpath(image_path, out).replace(os.sep, "/"))
        img_src = _url(f"img/{stem}.jpg")
        arts.append(
            f'<article id="{safe_stem}" data-any="{len(rows)}" '
            + " ".join(f'data-{k}="{n[k]}"' for k in NAME)
            + f"><h2>{safe_stem}<span>{html.escape(note)}</span></h2>"
            + f'<a class="full" href="{href}" target="_blank" title="Open original image">'
            + f'<img loading="lazy" width="{w}" height="{h}" style="height:auto" src="{img_src}" '
            + f'alt="{safe_stem}">'
            + f'<svg viewBox="0 0 {w} {h}">{"".join(_rect(r[1], r[0]) for r in rows)}</svg></a>'
            + f'<div class="crops">{crops}</div></article>'
        )
    checks = "".join(
        f'<label><input type="checkbox" checked value="{k}"><i class="k {k}"></i>'
        f"{NAME[k].capitalize()} ({total[k]})</label>"
        for k in NAME
    )
    tp, fp, miss = total["tp"], total["fp"], total["miss"]
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + miss) if tp + miss else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    title = html.escape(f"{project.name} ({', '.join(project_classes.values())})")
    image_count = f"{len(data)} {'image' if len(data) == 1 else 'images'}"
    page = (
        f'<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
        f"<title>{title}</title><style>{CSS}</style><body><header><h1>{title}, {image_count}</h1>"
        f"<p>Precision {p:.2f}, recall {r:.2f}, F1 {f1:.2f} (IoU threshold 0.5). "
        f"Crop captions show SAM3 scores when available. Click a large image to open the original.</p>"
        f'{checks}<select id="view"><option value="all">All images</option>'
        f'<option value="fp">Images with wrong boxes</option>'
        f'<option value="miss">Images with missed boxes</option><option value="tp">Images with correct boxes</option>'
        f'<option value="none">Images without boxes</option></select>'
        f'<select id="order"><option value="fp">Most wrong boxes first</option>'
        f'<option value="miss">Most missed boxes first</option><option value="name">By name</option></select>'
        f'<span id="n"></span></header><main>{"".join(arts)}</main><script>{JS}</script></body></html>'
    )
    (out / "index.html").write_text(page, encoding="utf-8")
    return total


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render SAM3 labels against a truth folder as HTML.")
    parser.add_argument("project", type=Path)
    parser.add_argument("truth", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--ignore", nargs="+", action="extend", default=[], metavar="NAME")
    args = parser.parse_args(argv)
    try:
        total = build(args.project.resolve(), args.truth.resolve(), args.out.resolve(), args.ignore)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(args.out.resolve() / "index.html", total)
    return 0


if __name__ == "__main__":
    sys.exit(main())
