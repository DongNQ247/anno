"""`doctor`: verify GPU, checkpoint, datasets/data.yaml and datasets/images."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from anno import files
from anno.project import Project, checkpoint_path, read_objects

Status = Literal["ok", "warn", "fail"]
MIN_GIB = 4


@dataclass
class Check:
    name: str
    status: Status
    message: str


def _default_cuda() -> tuple[bool, int]:
    try:
        import torch
    except ImportError:
        return False, 0
    if not torch.cuda.is_available():
        return False, 0
    return True, round(torch.cuda.get_device_properties(0).total_memory / 2**30)


def _gpu(_p: Project, _checkpoint: str | None, cuda: Callable[[], tuple[bool, int]]) -> tuple[Status, str]:
    available, gib = cuda()
    if not available:
        return "fail", "no CUDA: SAM3 needs an NVIDIA GPU"
    if gib < MIN_GIB:
        return "warn", f"GPU {gib} GiB, under {MIN_GIB} GiB: SAM3 may run out of memory"
    return "ok", f"CUDA, {gib} GiB"


def _checkpoint(_p: Project, checkpoint: str | None, _cuda: Callable[[], tuple[bool, int]]) -> tuple[Status, str]:
    try:
        path = checkpoint_path(checkpoint)
    except ValueError as e:
        return "fail", str(e)
    if path.is_file():
        return "ok", str(path)
    return "fail", f"no file {path}"


def _data_yaml(p: Project, _checkpoint: str | None, _cuda: Callable[[], tuple[bool, int]]) -> tuple[Status, str]:
    try:
        objects = read_objects(p)
    except ValueError as e:
        return "fail", str(e)
    unit = "class" if len(objects) == 1 else "classes"
    names = ", ".join(f"{i} = {name}" for i, name in enumerate(objects))
    return "ok", f"{len(objects)} {unit}: {names}"


def _images(p: Project, _checkpoint: str | None, _cuda: Callable[[], tuple[bool, int]]) -> tuple[Status, str]:
    if not p.images.is_dir():
        return "fail", "missing datasets/images folder"
    count = len(files.images(p.images))
    return ("ok", f"{count} images") if count else ("warn", "no images in datasets/images yet")


CHECKS = [("gpu", _gpu), ("checkpoint", _checkpoint), ("data.yaml", _data_yaml), ("images", _images)]


def check(p: Project, checkpoint: str | None, cuda: Callable[[], tuple[bool, int]] | None = None) -> list[Check]:
    probe_cuda = cuda or _default_cuda
    out: list[Check] = []
    for name, fn in CHECKS:
        try:
            status, message = fn(p, checkpoint, probe_cuda)
        except Exception as e:
            status, message = "fail", f"could not check: {e}"
        out.append(Check(name, status, message))
    return out
