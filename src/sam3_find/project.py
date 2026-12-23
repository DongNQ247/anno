"""Project paths, class definitions in data.yaml, and checkpoint lookup."""

import os
import shlex
from pathlib import Path

import yaml

from sam3_find import files


class Project:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.images = self.root / "datasets/images"
        self.labels = self.root / "datasets/labels"
        self.data_yaml = self.root / "datasets/data.yaml"
        self.cache = self.root / "work/cache"
        self.preview = self.root / "work/preview"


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


def claim_classes(p: Project, objects: list[str]) -> None:
    """Create datasets/data.yaml when absent (and no labels exist), or verify it matches `objects` in order."""
    expected = dict(enumerate(objects))
    if not p.data_yaml.exists():
        try:
            has_labels = any(entry.name.endswith(".txt") for entry in p.labels.iterdir())
        except FileNotFoundError:
            has_labels = False
        if has_labels:
            raise ValueError(
                "datasets/data.yaml is missing while datasets/labels/ already has .txt files: "
                "restore datasets/data.yaml or use a new project folder"
            )
        text = yaml.safe_dump({"names": expected}, allow_unicode=True, sort_keys=False)
        if files.write_new(p.data_yaml, text):
            return
    existing = read_classes(p.data_yaml, "datasets/data.yaml")
    if existing != expected:
        if sorted(existing) == list(range(len(existing))):
            cmd = "sam3-find " + " ".join(shlex.quote(existing[i]) for i in range(len(existing)))
            raise ValueError(
                f"datasets/data.yaml has classes {existing}, not {expected}: run {cmd} or use a new project folder"
            )
        raise ValueError(f"datasets/data.yaml has classes {existing}, not {expected}: use a new project folder")


def checkpoint_path(flag: str | None) -> Path:
    """--checkpoint, else SAM3_CHECKPOINT, with `~` expanded."""
    value = flag or os.environ.get("SAM3_CHECKPOINT")
    if not value:
        raise ValueError("no SAM3 checkpoint: pass --checkpoint PATH or set SAM3_CHECKPOINT")
    return Path(value).expanduser()
