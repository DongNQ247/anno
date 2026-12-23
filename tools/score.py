"""Score a project's YOLO labels against a ground-truth folder: score.py PROJECT TRUTH [--ignore NAME ...]."""

import argparse
import sys
from pathlib import Path
from typing import Any

from sam3_find import files
from sam3_find.detect import load_image
from sam3_find.geometry import Box, Det, iou
from sam3_find.project import read_classes


def read_labels(path: Path, size: tuple[int, int], classes: dict[int, str]) -> list[tuple[int, Box]]:
    """YOLO boxes or polygons as pixel boxes."""
    w, h = size
    out: list[tuple[int, Box]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if not parts:
            continue
        try:
            cls, values = int(parts[0]), [float(v) for v in parts[1:]]
        except ValueError as e:
            raise ValueError(f"{path.name}: unreadable line: {line}") from e
        if cls not in classes:
            raise ValueError(f"{path.name}: class {cls} is not in data.yaml")
        if len(values) == 4:
            cx, cy, bw, bh = values
            x0, x1, y0, y1 = cx - bw / 2, cx + bw / 2, cy - bh / 2, cy + bh / 2
        elif len(values) >= 6 and len(values) % 2 == 0:
            x0, x1 = min(values[0::2]), max(values[0::2])
            y0, y1 = min(values[1::2]), max(values[1::2])
        else:
            raise ValueError(f"{path.name}: unreadable line: {line}")
        out.append((cls, (x0 * w, y0 * h, x1 * w, y1 * h)))
    return out


def match_boxes(preds: list[Det], truth: list[Box], ignore: list[Box]) -> list[tuple[str, Box]]:
    """Match predictions to truth at IoU >= 0.5; one truth box per prediction, ignore overlaps marked 'ign'."""
    free = list(truth)
    rows: list[tuple[str, Box]] = []
    for _, box in sorted(preds, key=lambda d: d[0], reverse=True):
        best = max(free, key=lambda t: iou(box, t), default=None)
        if best is not None and iou(box, best) >= 0.5:
            free.remove(best)
            rows.append(("tp", box))
        elif any(iou(box, other) >= 0.5 for other in ignore):
            rows.append(("ign", box))
        else:
            rows.append(("fp", box))
    rows.extend(("miss", box) for box in free)
    return rows


def score(
    preds: dict[str, list[Det]], truth: dict[str, list[Box]], ignore: dict[str, list[Box]]
) -> tuple[int, int, int]:
    """(true positives, false positives, objects); a miss on an ignored region is not counted."""
    tp = fp = 0
    for name, dets in preds.items():
        for kind, _ in match_boxes(dets, truth.get(name, []), ignore.get(name, [])):
            if kind == "tp":
                tp += 1
            elif kind == "fp":
                fp += 1
    return tp, fp, sum(map(len, truth.values()))


def resolve_classes(
    project: Path, truth: Path, ignore: list[str]
) -> tuple[dict[int, str], dict[int, str], dict[int, int], set[int]]:
    """Load both data.yaml files and map project class ids to truth class ids by name."""
    project_classes = read_classes(project / "datasets/data.yaml")
    truth_yaml = truth / "data.yaml"
    truth_classes = read_classes(truth_yaml)
    truth_by_name = {name: cid for cid, name in truth_classes.items()}
    mapping: dict[int, int] = {}
    for proj_id, name in project_classes.items():
        if name not in truth_by_name:
            raise ValueError(f"class {name!r} is not in {truth_yaml}")
        mapping[proj_id] = truth_by_name[name]
    ignore_ids: set[int] = set()
    for name in ignore:
        if name not in truth_by_name:
            raise ValueError(f"ignored class {name!r} is not in {truth_yaml}")
        ignore_ids.add(truth_by_name[name])
    return project_classes, truth_classes, mapping, ignore_ids


def evaluate(project: Path, truth: Path, ignore: list[str] | None = None) -> dict[str, Any]:
    """Compare labeled images of `project` against `truth`, matching classes by name."""
    project_classes, truth_classes, mapping, ignore_ids = resolve_classes(project, truth, list(ignore or []))
    images = files.images(project / "datasets/images")
    truth_labels: dict[str, list[tuple[int, Box]]] = {}
    pred_labels: dict[str, list[tuple[int, Box]]] = {}
    for image_path in images:
        label_path = project / "datasets/labels" / f"{image_path.stem}.txt"
        if label_path.exists():
            size = load_image(image_path).size
            truth_labels[image_path.stem] = read_labels(truth / "labels" / label_path.name, size, truth_classes)
            pred_labels[image_path.stem] = read_labels(label_path, size, project_classes)

    classes_out: list[dict[str, Any]] = []
    for proj_id, name in project_classes.items():
        truth_id = mapping[proj_id]
        tp = fp = ign = miss = objects = 0
        for stem in pred_labels:
            preds = [(1.0, b) for c, b in pred_labels[stem] if c == proj_id]
            t_boxes = [b for c, b in truth_labels[stem] if c == truth_id]
            i_boxes = [b for c, b in truth_labels[stem] if c in ignore_ids]
            objects += len(t_boxes)
            for kind, _ in match_boxes(preds, t_boxes, i_boxes):
                if kind == "tp":
                    tp += 1
                elif kind == "fp":
                    fp += 1
                elif kind == "ign":
                    ign += 1
                else:
                    miss += 1
        classes_out.append({"name": name, "objects": objects, "tp": tp, "fp": fp, "ign": ign, "miss": miss})
    return {"project": project.name, "labeled": len(pred_labels), "total_images": len(images), "classes": classes_out}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score YOLO labels against a truth folder.")
    parser.add_argument("project", type=Path)
    parser.add_argument("truth", type=Path)
    parser.add_argument("--ignore", nargs="+", action="extend", default=[], metavar="NAME")
    args = parser.parse_args(argv)
    try:
        result = evaluate(args.project.resolve(), args.truth.resolve(), args.ignore)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"{result['project']}: {result['labeled']}/{result['total_images']} images labeled")
    for row in result["classes"]:
        tp, fp, n = row["tp"], row["fp"], row["objects"]
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / n if n else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        print(f"  {row['name']:12} objects {n:3} tp {tp:3} fp {fp:3} P {p:.2f} R {r:.2f} F1 {f1:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
