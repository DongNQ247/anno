"""Read and write YOLO segmentation masks and boxes."""

import math
from pathlib import Path

from anno.geometry import Det, Point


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
        out.append((cls, points))
    return out
