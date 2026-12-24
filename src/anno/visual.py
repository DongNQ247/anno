"""Render masks and optional boxes as a standalone HTML review page."""

import html
import os
import sys
from urllib.parse import quote

from anno import files, labels
from anno.detect import image_size
from anno.project import Project, check_classes

PALETTE = ("#e62828", "#1e90ff", "#2ecc71", "#f39c12", "#9b59b6")

CSS = """
*{box-sizing:border-box}
body{margin:0;background:#17191c;color:#e8eaed;font:15px/1.5 system-ui,sans-serif}
a{color:#8fb4ff}
header{position:sticky;top:0;z-index:2;background:#17191c;border-bottom:1px solid #363b42;padding:12px 24px}
h1{font-size:18px;margin:0 0 4px}
p{margin:0 0 8px;color:#aab1ba}
.controls{display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center}
label,select{white-space:nowrap}
select{background:#24282d;color:inherit;border:1px solid #4a515a;padding:4px 8px;font:inherit}
.k{display:inline-block;width:12px;height:12px;margin:0 5px -1px 2px;vertical-align:baseline}
main{max-width:1500px;margin:auto;padding:8px 24px 60px}
article{padding:20px 0;border-bottom:1px solid #363b42}
article h2{font-size:15px;margin:0 0 8px;font-weight:600}
article h2 span{font-weight:400;color:#aab1ba;margin-left:10px}
.full{position:relative;display:block}
.full img{width:100%;display:block}
svg{position:absolute;inset:0;width:100%;height:100%}
polygon.mask{fill-opacity:0.35;stroke-width:1.5;vector-effect:non-scaling-stroke}
rect.box{fill:none;stroke-width:2.5;vector-effect:non-scaling-stroke}
.hide-mask svg .mask,.hide-box svg .box{display:none}
"""

JS = """
const $=s=>[...document.querySelectorAll(s)];
$('header input').forEach(i=>i.onchange=()=>document.body.classList.toggle('hide-'+i.value,!i.checked));
function show(){
  const v=document.querySelector('#view').value;
  let n=0;
  $('article').forEach(e=>{
    const ok=v=='all'||(v=='with'?+e.dataset.any>0:+e.dataset.any==0);
    e.hidden=!ok;
    n+=ok;
  });
  document.querySelector('#n').textContent=n+(n===1?' image':' images');
}
document.querySelector('#view').onchange=show;
show();
"""


def _url(path_str: str) -> str:
    return html.escape(quote(path_str, safe="/"), quote=True)


def build(p: Project, objects: list[str]) -> int:
    """Write work/visual/index.html showing filled masks and optional box outlines."""
    check_classes(p, objects)
    if not p.images.is_dir():
        raise FileNotFoundError(f"missing datasets/images folder: {p.images}")
    pairs = [
        (img, files.label(p.masks, img.name))
        for img in files.images(p.images)
        if files.label(p.masks, img.name).is_file()
    ]
    if not pairs:
        raise ValueError("no mask files in datasets/masks: run anno mask first")

    p.visual.mkdir(parents=True, exist_ok=True)
    class_counts = [0] * len(objects)
    total_boxes = 0
    articles: list[str] = []
    failed: list[str] = []

    for img_path, mask_path in pairs:
        try:
            polygons = labels.read_masks(mask_path, len(objects))
            label_path = files.label(p.labels, img_path.name)
            boxes = labels.read_boxes(label_path, len(objects)) if label_path.is_file() else []
            w, h = image_size(img_path)
        except (OSError, ValueError) as e:
            failed.append(str(e))
            print(f"error: {e}", file=sys.stderr)
            continue

        shapes: list[str] = []
        for cls, points in polygons:
            color = PALETTE[cls % len(PALETTE)]
            pts = " ".join(f"{x * w:.2f},{y * h:.2f}" for x, y in points)
            shapes.append(f'<polygon class="mask cls-{cls}" points="{pts}" fill="{color}" stroke="{color}"/>')
            class_counts[cls] += 1
        for cls, (x0, y0, x1, y1) in boxes:
            color = PALETTE[cls % len(PALETTE)]
            shapes.append(
                f'<rect class="box cls-{cls}" x="{x0 * w:.2f}" y="{y0 * h:.2f}" '
                f'width="{(x1 - x0) * w:.2f}" height="{(y1 - y0) * h:.2f}" stroke="{color}"/>'
            )
            total_boxes += 1

        safe_stem = html.escape(img_path.stem, quote=True)
        rel = _url(os.path.relpath(img_path, p.visual).replace(os.sep, "/"))
        count_any = len(polygons) + len(boxes)
        mask_count = f"{len(polygons)} {'mask' if len(polygons) == 1 else 'masks'}"
        box_count = f"{len(boxes)} {'box' if len(boxes) == 1 else 'boxes'}"
        note = f"{mask_count}, {box_count}" if count_any else "No objects"
        articles.append(
            f'<article id="{safe_stem}" data-any="{count_any}">'
            f"<h2>{html.escape(img_path.name)}<span>{html.escape(note)}</span></h2>"
            f'<a class="full" href="{rel}" target="_blank" title="Open original image">'
            f'<img loading="lazy" width="{w}" height="{h}" style="height:auto" src="{rel}" alt="{safe_stem}">'
            f'<svg viewBox="0 0 {w} {h}">{"".join(shapes)}</svg></a></article>'
        )

    total_masks = sum(class_counts)
    hide_css = "".join(f".hide-cls-{i} svg .cls-{i}{{display:none}}" for i in range(len(objects)))
    class_checks = "".join(
        f'<label><input type="checkbox" checked value="cls-{i}">'
        f'<i class="k" style="background:{PALETTE[i % len(PALETTE)]}"></i>'
        f"{html.escape(name)} ({class_counts[i]})</label>"
        for i, name in enumerate(objects)
    )
    title = html.escape(f"{p.root.name} ({', '.join(objects)})")
    image_count = f"{len(articles)} {'image' if len(articles) == 1 else 'images'}"
    mask_count = f"{total_masks} {'mask' if total_masks == 1 else 'masks'}"
    box_count = f"{total_boxes} {'box' if total_boxes == 1 else 'boxes'}"
    page = (
        f'<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
        f"<title>{title}</title><style>{CSS}{hide_css}</style><body>"
        f"<header><h1>{title}, {image_count}</h1>"
        f"<p>{mask_count}, {box_count}. Click an image to open the original.</p>"
        f'<div class="controls">'
        f'<label><input type="checkbox" checked value="mask">Show masks</label>'
        f'<label><input type="checkbox" checked value="box">Show boxes</label>'
        f"{class_checks}"
        f'<select id="view">'
        f'<option value="all">All images</option>'
        f'<option value="with">Images with objects</option>'
        f'<option value="without">Images without objects</option>'
        f'</select><span id="n"></span></div></header>'
        f'<main>{"".join(articles)}</main><script>{JS}</script></body></html>'
    )
    files.write(p.visual / "index.html", page)
    print(f"Visual page: {p.visual / 'index.html'} ({len(articles)} images, {total_masks} mask, {total_boxes} box)")
    if failed:
        print(f"Failed images: {len(failed)}")
        for msg in failed:
            print(f"  {msg}")
    return 1 if failed else 0
