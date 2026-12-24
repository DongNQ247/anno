"""Project paths, init, data.yaml, class guard, and checkpoint lookup."""

import json
import os
from pathlib import Path

import yaml

from anno import files

SAMPLE_DATA_YAML = """\
# Add the objects to find (class ids start at 0 with no gaps).
# Example:
# names:
#   0: pothole
#   1: manhole cover
names: {}
"""


class Project:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.images = self.root / "datasets/images"
        self.masks = self.root / "datasets/masks"
        self.labels = self.root / "datasets/labels"
        self.data_yaml = self.root / "datasets/data.yaml"
        self.classes_json = self.masks / "classes.json"
        self.cache = self.root / "work/cache"
        self.preview = self.root / "work/preview"
        self.visual = self.root / "work/visual"
        self.zip_path = self.root / "dataset.zip"


def init(p: Project) -> tuple[list[str], list[str]]:
    """Create project folders and sample data.yaml without changing existing files."""
    created: list[str] = []
    kept: list[str] = []
    for name, folder in (("datasets/images", p.images), ("datasets/masks", p.masks), ("datasets/labels", p.labels)):
        if folder.is_dir():
            kept.append(name)
        else:
            folder.mkdir(parents=True, exist_ok=True)
            created.append(name)
    if files.write_new(p.data_yaml, SAMPLE_DATA_YAML):
        created.append("datasets/data.yaml")
    else:
        kept.append("datasets/data.yaml")
    return created, kept


class _StrictLoader(yaml.SafeLoader):
    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict:
        if not isinstance(node, yaml.MappingNode):
            raise yaml.constructor.ConstructorError(
                None, None, f"expected a mapping node, but found {node.id}", node.start_mark
            )
        seen: set = set()
        for key_node, _ in node.value:
            if key_node.tag == "tag:yaml.org,2002:merge":
                raise yaml.constructor.ConstructorError(
                    "while constructing a mapping",
                    node.start_mark,
                    "merge key '<<' is not allowed; write the values out instead",
                    key_node.start_mark,
                )
            key = self.construct_object(key_node, deep=True)
            try:
                duplicate = key in seen
            except TypeError as exc:
                raise yaml.constructor.ConstructorError(
                    "while constructing a mapping",
                    node.start_mark,
                    f"found unhashable key ({exc})",
                    key_node.start_mark,
                ) from None
            if duplicate:
                raise yaml.constructor.ConstructorError(
                    "while constructing a mapping", node.start_mark, f"duplicate key {key!r}", key_node.start_mark
                )
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


def read_classes(path: Path, label: str | None = None) -> dict[int, str]:
    """Read class id -> name from a YOLO data.yaml (list or mapping)."""
    shown = label or str(path)
    try:
        data = yaml.load(path.read_text(encoding="utf-8"), Loader=_StrictLoader)
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as e:
        reason = " ".join(str(e).split())
        raise ValueError(f"cannot read {shown}: {reason}") from None
    if not isinstance(data, dict) or "names" not in data:
        raise ValueError(f"cannot read {shown}: missing 'names' mapping or list")
    names = data["names"]
    if isinstance(names, dict):
        raw = dict(names)
    elif isinstance(names, list):
        raw = dict(enumerate(names))
    else:
        raise ValueError(f"cannot read {shown}: 'names' must be a mapping or list")
    seen: set[str] = set()
    for class_id, name in raw.items():
        if type(class_id) is not int or class_id < 0:
            raise ValueError(f"cannot read {shown}: class id {class_id!r} must be an integer >= 0")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"cannot read {shown}: class {class_id} name must be a non-empty string")
        if name in seen:
            raise ValueError(f"cannot read {shown}: duplicate class name {name!r}")
        seen.add(name)
    return raw


def parse_objects(values: list[str]) -> list[str]:
    """Trim outer spaces and reject empty or case-insensitively duplicate object names."""
    if not values:
        raise ValueError("at least one object is required")
    out: list[str] = []
    seen: dict[str, str] = {}
    for value in values:
        name = value.strip()
        if not name:
            raise ValueError("object name cannot be empty")
        key = name.casefold()
        if key in seen:
            raise ValueError(f"duplicate object name: {seen[key]!r} and {name!r}")
        seen[key] = name
        out.append(name)
    return out


def read_objects(p: Project) -> list[str]:
    """Read ordered object names (ids 0..n-1) from datasets/data.yaml."""
    if not p.data_yaml.exists() and not p.data_yaml.is_symlink():
        raise ValueError("missing datasets/data.yaml: run anno init, add images and list your objects there")
    raw = read_classes(p.data_yaml, "datasets/data.yaml")
    if not raw:
        raise ValueError(
            "datasets/data.yaml has no objects in 'names': add at least one, e.g. names: {0: pothole}"
        )
    if sorted(raw) != list(range(len(raw))):
        raise ValueError(
            f"cannot read datasets/data.yaml: class ids {sorted(raw)} must be 0..{len(raw) - 1} with no gaps"
        )
    try:
        return parse_objects([raw[i] for i in range(len(raw))])
    except ValueError as e:
        raise ValueError(f"cannot read datasets/data.yaml: {e}") from None


def _has_txt(folder: Path) -> bool:
    try:
        return any(entry.name.endswith(".txt") for entry in folder.iterdir())
    except FileNotFoundError:
        return False


def _read_classes_json(p: Project) -> list[str]:
    try:
        data = json.loads(p.classes_json.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as e:
        reason = " ".join(str(e).split())
        raise ValueError(f"cannot read datasets/masks/classes.json: {reason}") from None
    if not isinstance(data, list) or not all(isinstance(item, str) for item in data):
        raise ValueError("cannot read datasets/masks/classes.json: expected a list of class names")
    return data


def _check_match(stored: list[str], objects: list[str]) -> None:
    if stored != objects:
        raise ValueError(
            f"datasets/masks/classes.json has classes {dict(enumerate(stored))}, "
            f"not datasets/data.yaml {dict(enumerate(objects))}: "
            "restore datasets/data.yaml, or stop any anno mask that is still running, "
            "move datasets/masks and datasets/labels away and run anno mask again "
            "(cached results are reused)"
        )


def check_classes(p: Project, objects: list[str]) -> None:
    """Verify classes.json matches `objects`, and refuse .txt files in masks/ or labels/ without classes.json."""
    if p.classes_json.exists() or p.classes_json.is_symlink():
        _check_match(_read_classes_json(p), objects)
        return
    found = [name for name, folder in (("datasets/masks", p.masks), ("datasets/labels", p.labels)) if _has_txt(folder)]
    if found:
        joined = " and ".join(found)
        raise ValueError(
            f"datasets/masks/classes.json is missing while {joined} already has .txt files: "
            "stop any anno mask that is still running, move datasets/masks and datasets/labels away "
            "and run anno mask again"
        )


def claim_classes(p: Project, objects: list[str]) -> None:
    """Verify classes.json matches `objects`, or create it when no .txt files exist in masks/ or labels/."""
    check_classes(p, objects)
    if p.classes_json.exists() or p.classes_json.is_symlink():
        return
    text = json.dumps(objects, ensure_ascii=False, indent=2) + "\n"
    if not files.write_new(p.classes_json, text):
        _check_match(_read_classes_json(p), objects)


def checkpoint_path(flag: str | None) -> Path:
    """--checkpoint, else SAM3_CHECKPOINT, with `~` expanded."""
    value = flag or os.environ.get("SAM3_CHECKPOINT")
    if not value:
        raise ValueError("no SAM3 checkpoint: pass --checkpoint PATH or set SAM3_CHECKPOINT")
    return Path(value).expanduser()
