"""Label the dataset or draw a preview, sharing one per-image loop."""

import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import cast

from PIL import ImageDraw, ImageFont

from sam3_find import files
from sam3_find.detect import image_size, load_image, raw
from sam3_find.geometry import Det, cross_class, merge
from sam3_find.project import Project, claim_classes

THRESHOLD = 0.5


def find_objects(p: Project, sam, path: Path, objects: list[str], threshold: float) -> list[tuple[int, Det]]:
    boxes = raw(p, sam, path, set(objects))
    found: list[tuple[int, Det]] = []
    for cls, name in enumerate(objects):
        found += [(cls, det) for det in merge(boxes[name]) if det[0] >= threshold]
    return cross_class(found)


def _yolo(found: list[tuple[int, Det]], size: tuple[int, int]) -> str:
    w, h = size
    lines = []
    for cls, (_, box) in found:
        x0, x1 = (min(max(v, 0), w) / w for v in (box[0], box[2]))
        y0, y1 = (min(max(v, 0), h) / h for v in (box[1], box[3]))
        lines.append(f"{cls} {(x0 + x1) / 2:.6f} {(y0 + y1) / 2:.6f} {x1 - x0:.6f} {y1 - y0:.6f}\n")
    return "".join(lines)


def _each(
    p: Project,
    sam,
    paths: list[Path],
    objects: list[str],
    threshold: float,
    handle: Callable[[Path, list[tuple[int, Det]]], None],
) -> tuple[list[str], float]:
    start = time.monotonic()
    print("Classes: " + ", ".join(f"{i} = {name}" for i, name in enumerate(objects)), flush=True)
    if paths:
        try:
            sam.load()
        except Exception as e:
            detail = str(e) or (
                "unexpected end of file (damaged file, such as sam3.pt)"
                if isinstance(e, EOFError)
                else type(e).__name__
            )
            raise RuntimeError(" ".join(detail.split())) from e
    failed: list[str] = []
    for n, path in enumerate(paths, 1):
        try:
            found = find_objects(p, sam, path, objects, threshold)
            handle(path, found)
            print(f"{n}/{len(paths)} {path.name}: {len(found)} box", flush=True)
        except Exception as e:
            failed.append(path.name)
            print(f"{n}/{len(paths)} {path.name}: error: {e}", flush=True)
    return failed, time.monotonic() - start


def _images_in(p: Project) -> list[Path]:
    if not p.images.is_dir():
        raise FileNotFoundError(f"missing datasets/images folder: {p.images}")
    return files.images(p.images)


def _print_failed(failed: list[str]) -> None:
    print(f"Failed images: {len(failed)}")
    for name in failed:
        print(f"  {name}")


def label(p: Project, sam, objects: list[str], threshold: float = THRESHOLD) -> int:
    all_images = _images_in(p)
    claim_classes(p, objects)
    pending = [path for path in all_images if not files.label(p.labels, path.name).exists()]
    skipped = len(all_images) - len(pending)
    done = 0
    count: Counter[int] = Counter()

    def save(path: Path, found: list[tuple[int, Det]]) -> None:
        nonlocal done, skipped
        text = _yolo(found, image_size(path))
        if files.write_new(files.label(p.labels, path.name), text):
            done += 1
            count.update(cls for cls, _ in found)
        else:
            skipped += 1

    failed, elapsed = _each(p, sam, pending, objects, threshold, save)
    print(f"\nLabeled images: {done}")
    for i, name in enumerate(objects):
        print(f"  {name}: {count[i]} box")
    print(f"Already labeled, left unchanged: {skipped}")
    _print_failed(failed)
    print(f"Threshold: {threshold:.2f} (change with --threshold)")
    print(f"Time: {elapsed:.1f} s")
    return 1 if failed else 0


def preview(p: Project, sam, objects: list[str], n: int, threshold: float = THRESHOLD) -> int:
    chosen = _images_in(p)[:n]
    p.preview.mkdir(parents=True, exist_ok=True)

    def draw_one(path: Path, found: list[tuple[int, Det]]) -> None:
        image = load_image(path)
        draw = ImageDraw.Draw(image)
        width = max(2, max(image.size) // 600)
        font = cast(ImageFont.FreeTypeFont, ImageFont.load_default(max(12, max(image.size) // 80)))
        for cls, (score, box) in found:
            draw.rectangle(box, outline=(230, 40, 40), width=width)
            text = f"{objects[cls]} {score:.2f}"
            draw.text((box[0], max(0, box[1] - font.size - 2)), text, fill=(230, 40, 40), font=font)
        image.save(p.preview / path.name)

    failed, elapsed = _each(p, sam, chosen, objects, threshold, draw_one)
    print(f"\nPreview images: {p.preview}")
    if failed:
        _print_failed(failed)
    print(f"Threshold: {threshold:.2f} (change with --threshold)")
    print(f"Time: {elapsed:.1f} s")
    return 1 if failed else 0
