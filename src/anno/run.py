"""Create mask files or draw a preview, sharing one per-image loop."""

import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import cast

from PIL import Image, ImageDraw, ImageFont

from anno import files, labels
from anno.detect import image_size, load_image, raw
from anno.geometry import Det, box_of, cross_class, merge
from anno.project import Project, check_classes, claim_classes

THRESHOLD = 0.5
PALETTE = ((230, 40, 40), (30, 144, 255), (46, 204, 113), (243, 156, 18), (155, 89, 182))


class _GuardError(ValueError):
    pass


class CudaBrokenError(RuntimeError):
    pass


def _has_class(error: BaseException, name: str) -> bool:
    return any(cls.__name__ == name for cls in type(error).__mro__)


def _is_cuda_broken(error: Exception) -> bool:
    return _has_class(error, "AcceleratorError") or (isinstance(error, RuntimeError) and "CUDA error" in str(error))


def _is_out_of_memory(error: Exception) -> bool:
    return _has_class(error, "OutOfMemoryError")


def _first_line(error: BaseException) -> str:
    lines = str(error).splitlines()
    return lines[0] if lines else type(error).__name__


def _check_marker(p: Project, objects: list[str]) -> None:
    if not p.classes_json.exists() and not p.classes_json.is_symlink():
        raise _GuardError(
            "datasets/masks/classes.json is missing: stop any anno mask that is still running, "
            "move datasets/masks and datasets/labels away and run anno mask again"
        )
    try:
        check_classes(p, objects)
    except ValueError as e:
        raise _GuardError(str(e)) from None


def find_objects(p: Project, sam, path: Path, objects: list[str], threshold: float) -> list[tuple[int, Det]]:
    dets = raw(p, sam, path, set(objects))
    found: list[tuple[int, Det]] = []
    for cls, name in enumerate(objects):
        found += [(cls, det) for det in merge(dets[name]) if det.score >= threshold]
    return cross_class(found)


def _each(
    p: Project,
    sam,
    paths: list[Path],
    objects: list[str],
    threshold: float,
    handle: Callable[[Path, list[tuple[int, Det]], int], None],
    stop_message: Callable[[str, str], str],
) -> tuple[list[str], int, float]:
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
    no_polygon = 0
    for n, path in enumerate(paths, 1):
        for attempt in range(2):
            retry = False
            try:
                found = find_objects(p, sam, path, objects, threshold)
                kept = [(cls, det) for cls, det in found if det.polygon]
                dropped = len(found) - len(kept)
                handle(path, kept, dropped)
                no_polygon += dropped
                note = f" ({dropped} without polygon)" if dropped else ""
                print(f"{n}/{len(paths)} {path.name}: {len(kept)} mask{note}", flush=True)
                break
            except _GuardError:
                raise
            except Exception as e:
                if _is_cuda_broken(e):
                    raise CudaBrokenError(stop_message(path.name, _first_line(e))) from None
                if attempt == 0 and _is_out_of_memory(e):
                    retry = True
                else:
                    failed.append(path.name)
                    print(f"{n}/{len(paths)} {path.name}: error: {e}", flush=True)
                    break
            if retry:
                try:
                    sam.free_memory()
                except Exception as e:
                    if _is_cuda_broken(e):
                        raise CudaBrokenError(stop_message(path.name, _first_line(e))) from None
                    failed.append(path.name)
                    print(f"{n}/{len(paths)} {path.name}: error: {e}", flush=True)
                    break
    return failed, no_polygon, time.monotonic() - start


def _images_in(p: Project) -> list[Path]:
    if not p.images.is_dir():
        raise FileNotFoundError(f"missing datasets/images folder: {p.images}")
    return files.images(p.images)


def _print_failed(failed: list[str]) -> None:
    print(f"Failed images: {len(failed)}")
    for name in failed:
        print(f"  {name}")


def mask(p: Project, sam, objects: list[str], threshold: float = THRESHOLD) -> int:
    all_images = _images_in(p)
    claim_classes(p, objects)
    pending = [path for path in all_images if not files.label(p.masks, path.name).exists()]
    skipped = len(all_images) - len(pending)
    done = 0
    count: Counter[int] = Counter()
    no_polygon = 0

    def save(path: Path, kept: list[tuple[int, Det]], dropped: int) -> None:
        nonlocal done, skipped, no_polygon
        text = labels.write_masks(kept, image_size(path))
        _check_marker(p, objects)
        if files.write_new(files.label(p.masks, path.name), text):
            done += 1
            no_polygon += dropped
            count.update(cls for cls, _ in kept)
        else:
            skipped += 1

    def stop_message(name: str, detail: str) -> str:
        return (
            f"CUDA stopped working at {name} ({detail}). {done + skipped} of {len(all_images)} images have a mask. "
            f"Run anno mask again to continue. If it stops at {name} again, move that image out of datasets/images."
        )

    failed, _, elapsed = _each(p, sam, pending, objects, threshold, save, stop_message)
    print(f"\nMasked images: {done}")
    for i, name in enumerate(objects):
        print(f"  {name}: {count[i]} mask")
    print(f"Skipped without polygon: {no_polygon}")
    print(f"Already masked, left unchanged: {skipped}")
    _print_failed(failed)
    print(f"Threshold: {threshold:.2f} (change with --threshold)")
    print(f"Time: {elapsed:.1f} s")
    return 1 if failed else 0


def preview(p: Project, sam, objects: list[str], n: int, threshold: float = THRESHOLD) -> int:
    chosen = _images_in(p)[:n]
    p.preview.mkdir(parents=True, exist_ok=True)
    saved = 0

    def draw_one(path: Path, kept: list[tuple[int, Det]], _dropped: int) -> None:
        nonlocal saved
        image = load_image(path).convert("RGBA")
        overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
        mask_draw = ImageDraw.Draw(overlay)
        for cls, det in kept:
            color = PALETTE[cls % len(PALETTE)]
            mask_draw.polygon(det.polygon, fill=(*color, 90))
        combined = Image.alpha_composite(image, overlay).convert("RGB")
        draw = ImageDraw.Draw(combined)
        width = max(2, max(combined.size) // 600)
        font = cast(ImageFont.FreeTypeFont, ImageFont.load_default(max(12, max(combined.size) // 80)))
        for cls, det in kept:
            color = PALETTE[cls % len(PALETTE)]
            box = box_of(det.polygon)
            draw.rectangle(box, outline=color, width=width)
            text = f"{objects[cls]} {det.score:.2f}"
            draw.text((box[0], max(0, box[1] - font.size - 2)), text, fill=color, font=font)
        combined.save(p.preview / path.name)
        saved += 1

    def stop_message(name: str, detail: str) -> str:
        return (
            f"CUDA stopped working at {name} ({detail}). {saved} of {len(chosen)} previews were saved. "
            f"Run anno preview again. If it stops at {name} again, move that image out of datasets/images."
        )

    failed, no_polygon, elapsed = _each(p, sam, chosen, objects, threshold, draw_one, stop_message)
    print(f"\nPreview images: {p.preview}")
    if no_polygon:
        print(f"Skipped without polygon: {no_polygon}")
    if failed:
        _print_failed(failed)
    print(f"Threshold: {threshold:.2f} (change with --threshold)")
    print(f"Time: {elapsed:.1f} s")
    return 1 if failed else 0
