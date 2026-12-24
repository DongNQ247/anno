"""Pack images, data.yaml and labels (or masks) into dataset.zip atomically."""

import os
import secrets
import zipfile
from pathlib import Path

from anno import files, labels
from anno.project import Project, check_classes


def build(p: Project, objects: list[str], masks: bool = False) -> int:
    """Create dataset.zip with images/, labels/ and data.yaml, leaving out images without a label file."""
    check_classes(p, objects)
    if not p.images.is_dir():
        raise FileNotFoundError(f"missing datasets/images folder: {p.images}")
    if not p.data_yaml.is_file():
        raise FileNotFoundError(f"missing datasets/data.yaml: {p.data_yaml}")

    source = p.masks if masks else p.labels
    kind = "mask" if masks else "label"
    image_paths = files.images(p.images)
    pairs: list[tuple[Path, Path]] = []
    missing = 0
    for img_path in image_paths:
        lbl_path = files.label(source, img_path.name)
        if lbl_path.is_file():
            pairs.append((img_path, lbl_path))
        else:
            missing += 1
    if not pairs:
        shown = source.relative_to(p.root) if source.is_relative_to(p.root) else source
        raise ValueError(f"nothing to pack: no images have a {kind} file in {shown}")

    validator = labels.read_masks if masks else labels.read_boxes
    for _, lbl_path in pairs:
        validator(lbl_path, len(objects))

    p.zip_path.parent.mkdir(parents=True, exist_ok=True)
    while True:
        tmp = p.zip_path.parent / f".{p.zip_path.name}.{secrets.token_hex(4)}.tmp"
        try:
            zf = zipfile.ZipFile(tmp, "x", compression=zipfile.ZIP_DEFLATED)
            break
        except FileExistsError:
            continue
    try:
        with zf:
            zf.write(p.data_yaml, "data.yaml")
            for img_path, lbl_path in pairs:
                zf.write(img_path, f"images/{img_path.name}")
                zf.write(lbl_path, f"labels/{lbl_path.name}")
        os.replace(tmp, p.zip_path)
    finally:
        tmp.unlink(missing_ok=True)

    print(f"Packed: {p.zip_path.name} ({len(pairs)} images, {len(pairs)} {kind}s, data.yaml)")
    print(f"Left out without {kind} file: {missing}")
    return 0
