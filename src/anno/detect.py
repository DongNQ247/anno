"""SAM3 on the whole image and its tiles, mask-to-polygon conversion, and per-image mask cache."""

import gc
import json
import pickle
import struct
from pathlib import Path
from typing import TYPE_CHECKING, cast

import cv2
import numpy as np
from PIL import Image, ImageOps

from anno import files
from anno.geometry import LAYOUTS, Det, Point, is_cut, tiles
from anno.project import Project

if TYPE_CHECKING:
    from sam3.model.sam3_image_processor import Sam3Processor

FLOOR = 0.1
CACHE_VERSION = 1


def polygon(mask: np.ndarray) -> tuple[Point, ...]:
    """Largest outer contour above 0.5, simplified by at most 1 px; empty if fewer than 3 points or zero area."""
    array = np.asarray(mask)
    if array.ndim != 2:
        raise ValueError(f"mask must be 2D, got shape {array.shape}")
    binary = (array > 0.5).astype(np.uint8)
    if binary.size == 0 or not binary.any():
        return ()
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return ()
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) <= 0:
        return ()
    approx = cv2.approxPolyDP(contour, epsilon=1.0, closed=True)
    chosen = approx if len(approx) >= 3 and cv2.contourArea(approx) > 0 else contour
    if len(chosen) < 3 or cv2.contourArea(chosen) <= 0:
        return ()
    h, w = binary.shape
    return tuple(
        (min(max(float(x), 0.0), float(w)), min(max(float(y), 0.0), float(h)))
        for x, y in chosen.reshape(-1, 2)
    )


def _processor_class() -> type:
    import torch
    from sam3.model.sam3_image_processor import Sam3Processor

    class _LazyMaskProcessor(Sam3Processor):
        @torch.inference_mode()
        def _forward_grounding(self, state: dict) -> dict:
            from sam3.model import box_ops

            outputs = self.model.forward_grounding(
                backbone_out=state["backbone_out"],
                find_input=self.find_stage,
                geometric_prompt=state["geometric_prompt"],
                find_target=None,
            )

            out_bbox = outputs["pred_boxes"]
            out_logits = outputs["pred_logits"]
            out_masks = outputs["pred_masks"]
            out_probs = out_logits.sigmoid()
            presence_score = outputs["presence_logit_dec"].sigmoid().unsqueeze(1)
            out_probs = (out_probs * presence_score).squeeze(-1)

            keep = out_probs > self.confidence_threshold
            out_probs = out_probs[keep]
            out_masks = out_masks[keep]
            out_bbox = out_bbox[keep]

            boxes = box_ops.box_cxcywh_to_xyxy(out_bbox)

            img_h = state["original_height"]
            img_w = state["original_width"]
            scale_fct = torch.tensor([img_w, img_h, img_w, img_h]).to(self.device)
            boxes = boxes * scale_fct[None, :]

            state["masks"] = out_masks
            state["boxes"] = boxes
            state["scores"] = out_probs
            return state

    return _LazyMaskProcessor


class Sam3:
    def __init__(self, checkpoint: Path, device: str = "cuda"):
        self.checkpoint = Path(checkpoint)
        self.device = device
        self._processor: Sam3Processor | None = None

    @property
    def signature(self) -> str:
        stat = self.checkpoint.stat()
        return f"{stat.st_size}:{stat.st_mtime_ns}"

    def load(self) -> None:
        if self._processor is not None:
            return
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"SAM3 checkpoint not found: {self.checkpoint}")
        from sam3.model_builder import build_sam3_image_model

        try:
            model = build_sam3_image_model(
                checkpoint_path=str(self.checkpoint), load_from_HF=False, device=self.device
            )
        except (pickle.PickleError, EOFError, IndexError, struct.error, RuntimeError) as e:
            if isinstance(e, RuntimeError) and not str(e).startswith(("PytorchStreamReader failed", "unexpected EOF")):
                raise
            raise RuntimeError(f"cannot read SAM3 checkpoint {self.checkpoint}: check the download") from e
        self._processor = _processor_class()(model, device=self.device, confidence_threshold=FLOOR)

    def free_memory(self) -> None:
        gc.collect()
        import torch

        torch.cuda.empty_cache()

    def _autocast(self):
        import torch

        return torch.autocast(self.device.split(":")[0], dtype=torch.bfloat16)

    def encode(self, image: Image.Image) -> dict:
        self.load()
        with self._autocast():
            return cast("Sam3Processor", self._processor).set_image(image)

    def find(self, state: dict, phrase: str) -> list[Det]:
        import torch

        processor = cast("Sam3Processor", self._processor)
        out: dict | None = None
        try:
            with self._autocast():
                processor.reset_all_prompts(state)
                out = processor.set_text_prompt(prompt=phrase, state=state)
                size = (state["original_height"], state["original_width"])
                scores = out["scores"].detach().float().cpu().tolist()
                boxes = out["boxes"].detach().float().cpu().tolist()
                dets: list[Det] = []
                for score, box, raw_mask in zip(scores, boxes, out["masks"], strict=True):
                    full_mask = None
                    try:
                        full_mask = (
                            torch.nn.functional.interpolate(
                                raw_mask[None, None], size=size, mode="bilinear", align_corners=False
                            ).sigmoid()
                            > 0.5
                        )
                        cpu_mask = full_mask.detach().cpu().numpy()
                    finally:
                        del full_mask, raw_mask
                    array = cpu_mask[0, 0]
                    x1, y1, x2, y2 = box
                    dets.append(Det(float(score), (float(x1), float(y1), float(x2), float(y2)), polygon(array)))
                return dets
        finally:
            del out
            processor.reset_all_prompts(state)


def load_image(path: Path) -> Image.Image:
    with Image.open(path) as source:
        return ImageOps.exif_transpose(source).convert("RGB")


def image_size(path: Path) -> tuple[int, int]:
    """Image (width, height) after EXIF/XMP orientation (header-only for JPEG/WebP/BMP; Pillow may decode PNG)."""
    with Image.open(path) as source:
        w, h = source.size
        orientation = source.getexif().get(274)
    return (h, w) if orientation in (5, 6, 7, 8) else (w, h)


def stamp(path: Path) -> list[int]:
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]


def read_cache(path: Path, key: list) -> dict:
    """Entries of a cache file written for the same `key`; anything else is empty."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data["entries"] if data["key"] == key else {}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def write_cache(path: Path, key: list, entries: dict) -> None:
    files.write(path, json.dumps({"key": key, "entries": entries}))


def cache_file(p: Project, path: Path, suffix: str) -> Path:
    """One mask cache file per image under work/cache/masks/."""
    return p.cache / "masks" / f"{path.name}{suffix}"


def _cache(p: Project, sam, path: Path) -> tuple[Path, list, dict]:
    file = cache_file(p, path, ".json")
    key = [CACHE_VERSION, sam.signature, stamp(path)]
    return file, key, read_cache(file, key)


def raw(p: Project, sam, path: Path, phrases: set[str]) -> dict[str, list[Det]]:
    """raw[phrase]: detections in image pixels across whole image and 2x2 tiles, cut boxes removed, duplicates kept."""
    file, key, entries = _cache(p, sam, path)
    image = None
    for cols, rows in LAYOUTS:
        done = entries.setdefault(f"{cols}x{rows}", {})
        missing = sorted(set(phrases) - set(done))
        if not missing:
            continue
        image = image or load_image(path)
        w, h = image.size
        found: dict[str, list] = {phrase: [] for phrase in missing}
        for tile in tiles(w, h, cols, rows):
            x0, y0 = tile[:2]
            state = sam.encode(image.crop(tile))
            try:
                for phrase in missing:
                    for det in sam.find(state, phrase):
                        if not is_cut(det.box, tile, w, h):
                            shifted_box = [det.box[0] + x0, det.box[1] + y0, det.box[2] + x0, det.box[3] + y0]
                            shifted_poly = [[px + x0, py + y0] for px, py in det.polygon]
                            found[phrase].append([det.score, shifted_box, shifted_poly])
            finally:
                del state
        done.update(found)
        write_cache(file, key, entries)
    return {
        phrase: [
            Det(
                float(score),
                (float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                tuple((float(px), float(py)) for px, py in poly),
            )
            for cols, rows in LAYOUTS
            for score, box, poly in entries[f"{cols}x{rows}"][phrase]
        ]
        for phrase in phrases
    }
