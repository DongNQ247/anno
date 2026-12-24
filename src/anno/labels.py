"""Read and write YOLO segmentation masks and boxes."""

import math
import sys
from collections import Counter
from pathlib import Path

from anno import files
from anno.geometry import Box, Det, Point, box_of
from anno.project import Project, check_classes


def write_masks(dets: list[tuple[int, Det]], size: tuple[int, int]) -> str:
    """Format detections as YOLO polygon lines clamped to `size` with 6 decimals."""
    w, h = size
    lines: list[str] = []
    for cls, det in dets:
        if len(det.polygon) < 3:
            raise ValueError(f"polygon for class {cls} must have at least 3 points, got {len(det.polygon)}")
        coords = " ".join(
            f"{min(max(x, 0.0), w) / w:.6f} {min(max(y, 0.0), h) / h:.6f}" for x, y in det.polygon
        )
        lines.append(f"{cls} {coords}\n")
    return "".join(lines)


def read_masks(path: Path, classes: int) -> list[tuple[int, list[Point]]]:
    """Read YOLO polygon lines from `path`, raising ValueError with file name and line number on bad lines."""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        raise ValueError(f"{path.name}: {e}") from None
    out: list[tuple[int, list[Point]]] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        try:
            cls = int(parts[0])
        except ValueError:
            raise ValueError(f"{path.name}:{lineno}: invalid class id {parts[0]!r}") from None
        if not 0 <= cls < classes:
            raise ValueError(f"{path.name}:{lineno}: class id {cls} is out of range 0..{classes - 1}")
        raw_vals = parts[1:]
        if len(raw_vals) < 6 or len(raw_vals) % 2 != 0:
            raise ValueError(
                f"{path.name}:{lineno}: polygon must have at least 3 x y pairs (got {len(raw_vals)} numbers)"
            )
        coords: list[float] = []
        for token in raw_vals:
            try:
                value = float(token)
            except ValueError:
                raise ValueError(f"{path.name}:{lineno}: invalid number {token!r}") from None
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{path.name}:{lineno}: coordinate {token!r} must be between 0 and 1")
            coords.append(value)
        points = [(coords[i], coords[i + 1]) for i in range(0, len(coords), 2)]
        x0, y0, x1, y1 = box_of(points)
        if x1 <= x0 or y1 <= y0:
            raise ValueError(f"{path.name}:{lineno}: polygon has zero width or height")
        out.append((cls, points))
    return out


def read_boxes(path: Path, classes: int) -> list[tuple[int, Box]]:
    """Read YOLO box lines from `path` as normalized `(x1, y1, x2, y2)` boxes."""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        raise ValueError(f"{path.name}: {e}") from None
    out: list[tuple[int, Box]] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        try:
            cls = int(parts[0])
        except ValueError:
            raise ValueError(f"{path.name}:{lineno}: invalid class id {parts[0]!r}") from None
        if not 0 <= cls < classes:
            raise ValueError(f"{path.name}:{lineno}: class id {cls} is out of range 0..{classes - 1}")
        if len(parts) != 5:
            raise ValueError(f"{path.name}:{lineno}: box line must have 5 values (got {len(parts)})")
        vals: list[float] = []
        for token in parts[1:]:
            try:
                value = float(token)
            except ValueError:
                raise ValueError(f"{path.name}:{lineno}: invalid number {token!r}") from None
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{path.name}:{lineno}: coordinate {token!r} must be between 0 and 1")
            vals.append(value)
        cx, cy, bw, bh = vals
        x0 = min(max(cx - bw / 2, 0.0), 1.0)
        y0 = min(max(cy - bh / 2, 0.0), 1.0)
        x1 = min(max(cx + bw / 2, 0.0), 1.0)
        y1 = min(max(cy + bh / 2, 0.0), 1.0)
        out.append((cls, (x0, y0, x1, y1)))
    return out


def _format_boxes(polygons: list[tuple[int, list[Point]]]) -> str:
    lines: list[str] = []
    for cls, points in polygons:
        x0, y0, x1, y1 = box_of(points)
        lines.append(f"{cls} {(x0 + x1) / 2:.6f} {(y0 + y1) / 2:.6f} {x1 - x0:.6f} {y1 - y0:.6f}\n")
    return "".join(lines)


def box(p: Project, objects: list[str], force: bool = False) -> int:
    """Create YOLO box labels in datasets/labels from polygons in datasets/masks."""
    check_classes(p, objects)
    mask_files = sorted(f for f in p.masks.iterdir() if f.suffix == ".txt") if p.masks.is_dir() else []
    if not mask_files:
        raise ValueError("no mask files in datasets/masks: run anno mask first")

    done = 0
    skipped = 0
    older = 0
    count: Counter[int] = Counter()
    failed: list[str] = []

    for mask_path in mask_files:
        label_path = p.labels / mask_path.name
        try:
            if label_path.is_dir():
                raise IsADirectoryError(f"is a directory: {label_path}")
            if not force and label_path.exists():
                skipped += 1
                if label_path.stat().st_mtime_ns < mask_path.stat().st_mtime_ns:
                    older += 1
                continue
            polygons = read_masks(mask_path, len(objects))
            text = _format_boxes(polygons)
            if force:
                files.write(label_path, text)
                done += 1
                count.update(cls for cls, _ in polygons)
            elif files.write_new(label_path, text):
                done += 1
                count.update(cls for cls, _ in polygons)
            else:
                skipped += 1
        except (OSError, ValueError) as e:
            detail = str(e) if mask_path.name in str(e) else f"{mask_path.name}: {e}"
            failed.append(detail)
            print(f"error: {detail}", file=sys.stderr)

    print(f"Boxed images: {done}")
    for i, name in enumerate(objects):
        print(f"  {name}: {count[i]} box")
    print(f"Already boxed, left unchanged: {skipped}")
    if not force and older:
        print(f"Boxes older than their mask: {older} (run anno box --force to update)")
    if failed:
        print(f"Failed masks: {len(failed)}")
        for msg in failed:
            print(f"  {msg}")
    return 1 if failed else 0
