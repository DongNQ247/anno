import json
import os
import pickle
import struct
import sys
import types
import zlib

import numpy as np
import pytest
import torch
from conftest import FakeSam, rect_poly
from PIL import Image, JpegImagePlugin, PngImagePlugin, WebPImagePlugin

from anno.detect import CACHE_VERSION, Sam3, cache_file, image_size, load_image, polygon, raw, stamp, write_cache
from anno.geometry import Det


def _det(score, box, poly=None):
    return Det(score, box, rect_poly(box) if poly is None else poly)


def test_polygon_rectangle_gives_corners_inside_mask():
    mask = np.zeros((100, 120), dtype=np.float32)
    mask[20:60, 10:50] = 0.8
    poly = polygon(mask)
    assert len(poly) == 4
    assert set(poly) == {(10.0, 20.0), (49.0, 20.0), (49.0, 59.0), (10.0, 59.0)}
    assert all(0 <= x <= 120 and 0 <= y <= 100 for x, y in poly)


def test_polygon_threshold_is_strictly_above_half():
    mask = np.zeros((50, 50), dtype=np.float32)
    mask[10:30, 10:30] = 0.5
    assert polygon(mask) == ()
    mask[10:30, 10:30] = 0.51
    assert len(polygon(mask)) == 4


def test_polygon_two_parts_gives_larger_and_fills_hole():
    mask = np.zeros((100, 100), dtype=np.float32)
    # Smaller part
    mask[5:15, 5:15] = 1.0
    # Larger part with a hole in the middle
    mask[30:80, 40:90] = 1.0
    mask[45:65, 55:75] = 0.0
    poly = polygon(mask)
    assert len(poly) == 4
    assert set(poly) == {(40.0, 30.0), (89.0, 30.0), (89.0, 79.0), (40.0, 79.0)}


@pytest.mark.parametrize("kind", ["empty", "one_pixel", "h_line", "v_line"])
def test_polygon_degenerate_masks_give_empty(kind):
    mask = np.zeros((50, 50), dtype=np.float32)
    if kind == "one_pixel":
        mask[20, 20] = 1.0
    elif kind == "h_line":
        mask[20, 10:40] = 1.0
    elif kind == "v_line":
        mask[10:40, 20] = 1.0
    assert polygon(mask) == ()


def test_polygon_rejects_non_2d_mask():
    with pytest.raises(ValueError, match="2D"):
        polygon(np.zeros((2, 10, 10), dtype=np.float32))


def test_polygon_simplifies_within_one_pixel():
    yy, xx = np.ogrid[:200, :200]
    mask = ((xx - 100) ** 2 + (yy - 100) ** 2 <= 60**2).astype(np.float32)
    poly = polygon(mask)
    assert 8 <= len(poly) < 100
    assert all(0 <= x <= 200 and 0 <= y <= 200 for x, y in poly)


@pytest.mark.parametrize(
    "y0, y1, x0, x1",
    [
        (10, 12, 10, 40),  # 2x30 strip
        (10, 12, 10, 12),  # 2x2 square
    ],
)
def test_polygon_falls_back_to_unsimplified_contour_when_approx_collapses(y0, y1, x0, x1):
    mask = np.zeros((50, 50), dtype=np.float32)
    mask[y0:y1, x0:x1] = 1.0
    poly = polygon(mask)
    assert len(poly) == 4
    assert set(poly) == {
        (float(x0), float(y0)),
        (float(x1 - 1), float(y0)),
        (float(x1 - 1), float(y1 - 1)),
        (float(x0), float(y1 - 1)),
    }


def test_sam3_find_converts_masks_on_cpu_clears_state_and_returns_plain_dets(tmp_path, monkeypatch):
    cpu_calls = []

    class SpyTensor:
        def __init__(self, tensor):
            self._t = tensor

        def sigmoid(self):
            return SpyTensor(self._t.sigmoid())

        def __gt__(self, other):
            return SpyTensor(self._t > other)

        def detach(self):
            return self

        def cpu(self):
            cpu_calls.append(self._t.shape)
            return self._t.cpu()

    real_interpolate = torch.nn.functional.interpolate
    monkeypatch.setattr(
        torch.nn.functional,
        "interpolate",
        lambda *args, **kwargs: SpyTensor(real_interpolate(*args, **kwargs)),
    )

    mask_tensor = torch.full((2, 60, 80), -10.0, dtype=torch.bfloat16)
    mask_tensor[0, 10:30, 20:50] = 10.0

    class FakeProcessor:
        def __init__(self):
            self.resets = 0

        def reset_all_prompts(self, state):
            self.resets += 1
            for key in ("geometric_prompt", "boxes", "masks", "masks_logits", "scores"):
                state.pop(key, None)

        def set_text_prompt(self, prompt, state):
            assert prompt == "pothole"
            state["masks"] = mask_tensor
            state["boxes"] = torch.tensor([[20.0, 10.0, 50.0, 30.0], [1.0, 1.0, 5.0, 5.0]], dtype=torch.bfloat16)
            state["scores"] = torch.tensor([0.9, 0.7], dtype=torch.bfloat16)
            return state

    sam = Sam3(tmp_path / "sam3.pt", device="cpu")
    processor = FakeProcessor()
    sam._processor = processor
    state = {"backbone_out": {}, "original_height": 60, "original_width": 80}
    dets = sam.find(state, "pothole")
    assert len(cpu_calls) == 2
    assert processor.resets == 2
    assert not any(key in state for key in ("masks_logits", "masks", "boxes", "scores"))
    assert len(dets) == 2
    assert isinstance(dets[0], Det)
    assert isinstance(dets[0].score, float)
    assert dets[0].box == (20.0, 10.0, 50.0, 30.0)
    assert set(dets[0].polygon) == {(20.0, 10.0), (49.0, 10.0), (49.0, 29.0), (20.0, 29.0)}
    assert dets[1].polygon == ()
    assert all(type(coord) is float for pt in dets[0].polygon for coord in pt)


def test_sam3_find_clears_state_on_conversion_failure(tmp_path, monkeypatch):
    mask_tensor = torch.full((1, 10, 10), -10.0, dtype=torch.float32)

    class FakeProcessor:
        def __init__(self):
            self.resets = 0

        def reset_all_prompts(self, state):
            self.resets += 1
            for key in ("geometric_prompt", "boxes", "masks", "masks_logits", "scores"):
                state.pop(key, None)

        def set_text_prompt(self, prompt, state):
            state["masks"] = mask_tensor
            state["boxes"] = torch.tensor([[0.0, 0.0, 5.0, 5.0]], dtype=torch.float32)
            state["scores"] = torch.tensor([0.9], dtype=torch.float32)
            return state

    def boom(_mask):
        raise ValueError("bad mask")

    monkeypatch.setattr("anno.detect.polygon", boom)
    sam = Sam3(tmp_path / "sam3.pt", device="cpu")
    processor = FakeProcessor()
    sam._processor = processor
    state = {"backbone_out": {}, "original_height": 10, "original_width": 10}
    with pytest.raises(ValueError, match="bad mask"):
        sam.find(state, "pothole")
    assert processor.resets == 2
    assert not any(key in state for key in ("masks_logits", "masks", "boxes", "scores"))


def test_raw_releases_tile_state_before_next_encode(project, image_file):
    events = []

    class TrackedState:
        def __init__(self, idx):
            self.idx = idx

        def __del__(self):
            events.append(f"del-{self.idx}")

    class TrackingSam:
        signature = "track"

        def __init__(self):
            self.count = 0

        def encode(self, image):
            self.count += 1
            events.append(f"enc-{self.count}")
            return TrackedState(self.count)

        def find(self, state, phrase):
            return []

    raw(project, TrackingSam(), image_file, {"a"})
    assert events == [
        "enc-1",
        "del-1",
        "enc-2",
        "del-2",
        "enc-3",
        "del-3",
        "enc-4",
        "del-4",
        "enc-5",
        "del-5",
    ]


def test_raw_encodes_once_per_tile_and_caches(project, fake_sam, image_file):
    raw(project, fake_sam, image_file, {"a", "b"})
    assert fake_sam.encodes == 5 and fake_sam.finds == 10
    raw(project, fake_sam, image_file, {"a"})
    assert fake_sam.encodes == 5


def test_raw_offsets_boxes_and_polygons_and_drops_cut_ones(project, image_file):
    # one box well inside every tile, one touching the left edge of every tile
    sam = FakeSam(
        lambda tile, phrase: [
            _det(0.9, (100, 100, 150, 150), ((102, 104), (148, 104), (148, 146))),
            _det(0.5, (0, 100, 50, 150), ((5, 105), (45, 105), (45, 145))),
        ]
    )
    out = raw(project, sam, image_file, {"a"})
    two = out["a"]
    expected_shifted = Det(0.9, (544, 322, 594, 372), ((546, 326), (592, 326), (592, 368)))
    assert expected_shifted in two  # offset by the last tile (444, 222)
    assert len(two) == 2 + 4 + 2  # full image, four inner boxes, edge box only in the two left tiles


def test_cache_dropped_when_checkpoint_or_image_changes(project, fake_sam, image_file):
    raw(project, fake_sam, image_file, {"a"})
    fake_sam.signature = "other"
    raw(project, fake_sam, image_file, {"a"})
    assert fake_sam.encodes == 10
    os.utime(image_file, ns=(1, 1))
    raw(project, fake_sam, image_file, {"a"})
    assert fake_sam.encodes == 15


def test_cache_written_before_the_cleanup_is_still_used(project, fake_sam, image_file):
    entries = {"1x1": {"a": [[0.9, [1, 2, 3, 4], [[1, 2], [3, 2], [3, 4]]]]}, "2x2": {"a": []}}
    write_cache(
        cache_file(project, image_file, ".json"),
        [CACHE_VERSION, fake_sam.signature, stamp(image_file)],
        entries,
    )
    assert raw(project, fake_sam, image_file, {"a"}) == {
        "a": [Det(0.9, (1, 2, 3, 4), ((1, 2), (3, 2), (3, 4)))]
    }
    assert fake_sam.encodes == 0


def test_mask_cache_literal_json_format_and_reuse_without_encode(project, fake_sam):
    img_path = project.images / "sample.jpg"
    Image.new("RGB", (1000, 500)).save(img_path)
    stat = img_path.stat()
    target = project.root / "work/cache/masks/sample.jpg.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "key": [CACHE_VERSION, fake_sam.signature, [stat.st_size, stat.st_mtime_ns]],
        "entries": {
            "1x1": {
                "pothole": [[0.9, [1, 2, 3, 4], [[1, 2], [3, 2], [3, 4]]]],
                "extra phrase": [[0.8, [5, 6, 7, 8], [[5, 6], [7, 6], [7, 8]]]],
            },
            "2x2": {
                "pothole": [[0.7, [10, 20, 30, 40], []]],
                "extra phrase": [],
            },
        },
    }
    target.write_text(json.dumps(payload), encoding="utf-8")
    assert raw(project, fake_sam, img_path, {"pothole"}) == {
        "pothole": [
            Det(0.9, (1, 2, 3, 4), ((1, 2), (3, 2), (3, 4))),
            Det(0.7, (10, 20, 30, 40), ()),
        ]
    }
    assert fake_sam.encodes == 0 and fake_sam.finds == 0


def test_cache_wrong_version_is_ignored_and_old_box_cache_is_untouched(project, image_file):
    stat = image_file.stat()
    # Old box cache in work/cache/datasets/ must be neither read nor deleted.
    old_cache = project.root / "work/cache/datasets" / f"{image_file.name}.json"
    old_cache.parent.mkdir(parents=True, exist_ok=True)
    old_bytes = json.dumps(
        {
            "key": ["fake", [stat.st_size, stat.st_mtime_ns]],
            "entries": {"1x1": {"a": [[0.9, [1, 2, 3, 4]]]}, "2x2": {"a": []}},
        }
    ).encode("utf-8")
    old_cache.write_bytes(old_bytes)

    # Mask cache with wrong version must be ignored.
    new_cache = project.root / "work/cache/masks" / f"{image_file.name}.json"
    new_cache.parent.mkdir(parents=True, exist_ok=True)
    new_cache.write_text(
        json.dumps(
            {
                "key": [CACHE_VERSION + 1, "fake", [stat.st_size, stat.st_mtime_ns]],
                "entries": {"1x1": {"a": [[0.9, [1, 2, 3, 4], [[1, 2], [3, 2], [3, 4]]]]}, "2x2": {"a": []}},
            }
        ),
        encoding="utf-8",
    )
    sam = FakeSam(lambda tile, phrase: [_det(0.8, (20, 20, 40, 40))])
    out = raw(project, sam, image_file, {"a"})
    assert sam.encodes == 5
    assert old_cache.read_bytes() == old_bytes
    saved = json.loads(new_cache.read_text(encoding="utf-8"))
    assert saved["key"] == [CACHE_VERSION, "fake", [stat.st_size, stat.st_mtime_ns]]
    assert saved["entries"]["1x1"]["a"] == [
        [0.8, [20, 20, 40, 40], [[20.0, 20.0], [40.0, 20.0], [40.0, 40.0], [20.0, 40.0]]]
    ]
    assert out["a"][0] == _det(0.8, (20, 20, 40, 40))


def test_load_image_applies_exif(tmp_path):
    img = Image.new("RGB", (40, 20))
    exif = img.getexif()
    exif[274] = 6
    img.save(tmp_path / "r.jpg", exif=exif)
    assert load_image(tmp_path / "r.jpg").size == (20, 40)


def test_signature_follows_checkpoint_without_loading_model(tmp_path):
    (tmp_path / "ck.pt").write_bytes(b"abc")
    sam = Sam3(tmp_path / "ck.pt")
    assert sam.signature.startswith("3:")


def test_sam3_load_missing_checkpoint_raises_file_not_found(tmp_path):
    ckpt = tmp_path / "missing.pt"
    with pytest.raises(FileNotFoundError, match=str(ckpt)):
        Sam3(ckpt).load()


@pytest.mark.parametrize("orientation", [1, 3, 5, 6, 7, 8])
def test_image_size_matches_load_image(tmp_path, monkeypatch, orientation):
    path = tmp_path / "r.jpg"
    img = Image.new("RGB", (40, 20))
    exif = img.getexif()
    exif[274] = orientation
    img.save(path, exif=exif)
    expected = load_image(path).size
    monkeypatch.setattr(JpegImagePlugin.JpegImageFile, "load", lambda self: pytest.fail("decoded JPEG pixels"))
    assert image_size(path) == expected


def _pack_png_chunk(ctype: bytes, data: bytes) -> bytes:
    return struct.pack(">I4s", len(data), ctype) + data + struct.pack(">I", zlib.crc32(ctype + data) & 0xFFFFFFFF)


def _split_png_chunks(path) -> tuple[bytes, list[tuple[bytes, bytes]]]:
    raw_bytes = path.read_bytes()
    pos, chunks = 8, []
    while pos < len(raw_bytes):
        length, ctype = struct.unpack(">I4s", raw_bytes[pos : pos + 8])
        chunks.append((ctype, raw_bytes[pos + 8 : pos + 8 + length]))
        pos += 12 + length
    return raw_bytes[:8], chunks


def _move_png_chunks_after_idat(path, types):
    sig, chunks = _split_png_chunks(path)
    moved = [c for c in chunks if c[0] in types]
    other = [c for c in chunks if c[0] not in types and c[0] != b"IEND"]
    iend = [c for c in chunks if c[0] == b"IEND"]
    assert moved
    path.write_bytes(sig + b"".join(_pack_png_chunk(c, d) for c, d in other + moved + iend))


def _xmp_orientation(orientation: int) -> str:
    return (
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        f'<rdf:Description xmlns:tiff="http://ns.adobe.com/tiff/1.0/" tiff:Orientation="{orientation}"/>'
        "</rdf:RDF></x:xmpmeta>"
    )


@pytest.mark.parametrize("kind", ["exif", "xmp", "xmp_zip", "raw_text", "raw_ztxt"])
@pytest.mark.parametrize("after_idat", [False, True])
@pytest.mark.parametrize("orientation", [1, 3, 5, 6, 7, 8])
def test_image_size_matches_load_image_for_png_metadata(tmp_path, kind, after_idat, orientation):
    path = tmp_path / "rot.png"
    img = Image.new("RGB", (40, 20))
    if kind == "exif":
        exif = img.getexif()
        exif[274] = orientation
        img.save(path, exif=exif)
    else:
        info = PngImagePlugin.PngInfo()
        if kind in ("xmp", "xmp_zip"):
            info.add_itxt("XML:com.adobe.xmp", _xmp_orientation(orientation), zip=(kind == "xmp_zip"))
        else:
            ex = Image.Exif()
            ex[274] = orientation
            raw_exif = ex.tobytes()
            profile = f"\nexif\n{len(raw_exif):8d}\n{raw_exif.hex()}\n"
            info.add_text("Raw profile type exif", profile, zip=(kind == "raw_ztxt"))
        img.save(path, pnginfo=info)
    if after_idat:
        _move_png_chunks_after_idat(path, {b"eXIf", b"iTXt", b"tEXt", b"zTXt"})
    assert image_size(path) == load_image(path).size


@pytest.mark.parametrize("default_image", [False, True])
@pytest.mark.parametrize("where", ["before_idat", "between_frames", "after_last_frame"])
def test_image_size_matches_load_image_for_apng(tmp_path, default_image, where):
    path = tmp_path / "anim.png"
    f1 = Image.new("RGB", (40, 20), "red")
    f2 = Image.new("RGB", (40, 20), "blue")
    f1.save(path, format="PNG", save_all=True, append_images=[f2], default_image=default_image)
    ex = Image.Exif()
    ex[274] = 6
    meta = (b"eXIf", ex.tobytes().removeprefix(b"Exif\x00\x00"))
    sig, chunks = _split_png_chunks(path)
    idat_idx = next(i for i, (c, _) in enumerate(chunks) if c == b"IDAT")
    if where == "before_idat":
        chunks.insert(idat_idx, meta)
    elif where == "between_frames":
        chunks.insert(idat_idx + 1, meta)
    else:
        chunks.insert(len(chunks) - 1, meta)
    path.write_bytes(sig + b"".join(_pack_png_chunk(c, d) for c, d in chunks))
    assert image_size(path) == load_image(path).size


@pytest.mark.parametrize("fmt, cls", [("JPEG", JpegImagePlugin.JpegImageFile), ("WEBP", WebPImagePlugin.WebPImageFile)])
@pytest.mark.parametrize("orientation", [1, 3, 5, 6, 7, 8])
def test_image_size_matches_load_image_for_jpeg_and_webp_xmp(tmp_path, monkeypatch, fmt, cls, orientation):
    path = tmp_path / f"rot.{fmt.lower()}"
    Image.new("RGB", (40, 20)).save(path, format=fmt, xmp=_xmp_orientation(orientation).encode())
    expected = load_image(path).size
    monkeypatch.setattr(cls, "load", lambda self: pytest.fail(f"decoded {fmt} pixels"))
    assert image_size(path) == expected


def _install_fake_sam3(monkeypatch, error=None, *, builder=None):
    sam3_pkg = types.ModuleType("sam3")
    sam3_model = types.ModuleType("sam3.model")
    processor_mod = types.ModuleType("sam3.model.sam3_image_processor")
    builder_mod = types.ModuleType("sam3.model_builder")

    class FakeProcessor:
        def __init__(self, model, device, confidence_threshold):
            pass

    def build_sam3_image_model(checkpoint_path, load_from_HF, device):
        if builder is not None:
            return builder(checkpoint_path, load_from_HF=load_from_HF, device=device)
        raise error

    processor_mod.Sam3Processor = FakeProcessor
    builder_mod.build_sam3_image_model = build_sam3_image_model
    for name, mod in (
        ("sam3", sam3_pkg),
        ("sam3.model", sam3_model),
        ("sam3.model.sam3_image_processor", processor_mod),
        ("sam3.model_builder", builder_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)


@pytest.mark.parametrize("kind", ["pickle", "eof", "index", "struct", "multiline_pickle"])
def test_unreadable_checkpoint_in_sam3_load_is_one_short_line(tmp_path, monkeypatch, kind):
    errors_by_kind = {
        "pickle": pickle.PickleError("bad pickle"),
        "eof": EOFError("unexpected EOF"),
        "index": IndexError("index out of range"),
        "struct": struct.error("unpack requires a buffer"),
        "multiline_pickle": pickle.UnpicklingError(
            "Weights only load failed.\nline 2\nline 3\nweights_only=False\nline 5\nline 6"
        ),
    }
    ckpt = tmp_path / "sam3.pt"
    ckpt.write_bytes(b"bad")
    _install_fake_sam3(monkeypatch, errors_by_kind[kind])

    with pytest.raises(RuntimeError) as exc:
        Sam3(ckpt).load()
    message = str(exc.value)
    assert "\n" not in message
    assert str(ckpt) in message and "check the download" in message
    assert "weights_only" not in message.lower() and "pytorch" not in message.lower() and "line 2" not in message


@pytest.mark.parametrize(
    "modern,cut,expected_prefix",
    [
        (True, "half", "PytorchStreamReader failed"),
        (True, "minus_one", "PytorchStreamReader failed"),
        (False, "half", "unexpected EOF"),
    ],
)
def test_truncated_torch_checkpoint_in_sam3_load_is_one_short_line(tmp_path, monkeypatch, modern, cut, expected_prefix):
    def read_checkpoint(checkpoint_path, **kw):
        with open(checkpoint_path, "rb") as f:
            return torch.load(f, map_location="cpu", weights_only=True)

    ckpt = tmp_path / "sam3.pt"
    torch.save({"model": {"weights": torch.ones(128)}}, ckpt, _use_new_zipfile_serialization=modern)
    data = ckpt.read_bytes()
    size = len(data) // 2 if cut == "half" else len(data) - 1
    ckpt.write_bytes(data[:size])

    with pytest.raises(RuntimeError, match=f"^{expected_prefix}"):
        read_checkpoint(ckpt)

    _install_fake_sam3(monkeypatch, builder=read_checkpoint)
    with pytest.raises(RuntimeError) as exc:
        Sam3(ckpt).load()
    message = str(exc.value)
    assert "\n" not in message
    assert str(ckpt) in message and "check the download" in message
    assert "PytorchStreamReader" not in message and "unexpected EOF" not in message and "miniz" not in message


def test_sam3_load_preserves_cuda_oom_message(tmp_path, monkeypatch):
    ckpt = tmp_path / "sam3.pt"
    ckpt.write_bytes(b"bad")
    _install_fake_sam3(monkeypatch, RuntimeError("CUDA out of memory"))

    with pytest.raises(RuntimeError) as exc:
        Sam3(ckpt).load()
    message = str(exc.value)
    assert "CUDA out of memory" in message and "cannot read SAM3 checkpoint" not in message


@pytest.mark.parametrize("message", ["note: PytorchStreamReader failed", "note: unexpected EOF"])
def test_sam3_load_preserves_non_prefix_runtime_error(tmp_path, monkeypatch, message):
    ckpt = tmp_path / "sam3.pt"
    ckpt.write_bytes(b"bad")
    _install_fake_sam3(monkeypatch, RuntimeError(message))

    with pytest.raises(RuntimeError) as exc:
        Sam3(ckpt).load()
    assert str(exc.value) == message and "cannot read SAM3 checkpoint" not in str(exc.value)


def test_sam3_free_memory_calls_gc_then_empty_cache(tmp_path, monkeypatch):
    import gc

    events = []
    monkeypatch.setattr(gc, "collect", lambda: events.append("gc"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("empty_cache"))
    Sam3(tmp_path / "sam3.pt", device="cpu").free_memory()
    assert events == ["gc", "empty_cache"]


def _fake_sam3_model(dtype: torch.dtype, *, all_below_floor: bool = False):
    net_h = net_w = 288
    yy, xx = torch.meshgrid(
        torch.arange(net_h, dtype=torch.float32),
        torch.arange(net_w, dtype=torch.float32),
        indexing="ij",
    )
    radii = torch.linspace(1.2, 9.0, 12)
    masks = []
    boxes = []
    for i, r in enumerate(radii):
        cx = 40.35 + (i % 4) * 65.0
        cy = 55.25 + (i // 4) * 85.0
        dist = torch.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        logits = ((r - dist) * 4.0).clamp(-15.0, 15.0)
        masks.append(logits)
        boxes.append([cx / net_w, cy / net_h, (2.0 * float(r)) / net_w, (2.0 * float(r)) / net_h])
    if all_below_floor:
        pred_logits = torch.full((1, 12, 1), -5.0, dtype=dtype)
    else:
        pred_logits = torch.tensor(
            [[[-5.0], [-3.5], [-2.8], [-2.5], [-1.0], [-0.2], [0.0], [0.4], [0.8], [1.2], [2.0], [3.0]]],
            dtype=dtype,
        )
    outputs = {
        "pred_boxes": torch.tensor([boxes], dtype=dtype),
        "pred_logits": pred_logits,
        "pred_masks": torch.stack(masks).unsqueeze(0).to(dtype),
        "presence_logit_dec": torch.tensor([[2.0]], dtype=dtype),
    }

    class FakeBackbone:
        def forward_text(self, prompts, device):
            return {}

    class FakeModel:
        backbone = FakeBackbone()

        def _get_dummy_prompt(self):
            return None

        def forward_grounding(self, backbone_out, find_input, geometric_prompt, find_target=None):
            return outputs

    return FakeModel()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("tile_w, tile_h", [(2760, 2070), (1200, 1600)])
def test_masks_match_sam3(tmp_path, dtype, tile_w, tile_h):
    from sam3.model.sam3_image_processor import Sam3Processor

    from anno.detect import FLOOR, _processor_class

    model = _fake_sam3_model(dtype)
    ref_processor = Sam3Processor(model, device="cpu", confidence_threshold=FLOOR)
    sam = Sam3(tmp_path / "sam3.pt", device="cpu")
    with sam._autocast():
        ref_state = ref_processor.set_text_prompt(
            prompt="pothole",
            state={"backbone_out": {}, "original_height": tile_h, "original_width": tile_w},
        )
    expected = [
        Det(float(score), (float(x1), float(y1), float(x2), float(y2)), polygon(mask[0].detach().cpu().numpy()))
        for score, (x1, y1, x2, y2), mask in zip(
            ref_state["scores"].detach().float().cpu().tolist(),
            ref_state["boxes"].detach().float().cpu().tolist(),
            ref_state["masks"],
            strict=True,
        )
    ]
    assert 0 < len(expected) < 12
    assert any(det.polygon for det in expected)

    sam._processor = _processor_class()(model, device="cpu", confidence_threshold=FLOOR)
    actual = sam.find({"backbone_out": {}, "original_height": tile_h, "original_width": tile_w}, "pothole")
    assert actual == expected


def test_masks_stay_at_network_size(tmp_path, monkeypatch):
    from anno.detect import FLOOR, _processor_class

    model = _fake_sam3_model(torch.float32)
    processor = _processor_class()(model, device="cpu", confidence_threshold=FLOOR)
    out = processor.set_text_prompt(
        prompt="pothole",
        state={"backbone_out": {}, "original_height": 1200, "original_width": 1600},
    )
    expected_n = len(out["scores"])
    assert expected_n > 0
    assert "masks_logits" not in out
    assert out["masks"].shape == (expected_n, 288, 288)

    calls = []
    real_interpolate = torch.nn.functional.interpolate

    def spy_interpolate(inp, *args, size=None, **kwargs):
        calls.append((tuple(inp.shape), size))
        return real_interpolate(inp, *args, size=size, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "interpolate", spy_interpolate)
    sam = Sam3(tmp_path / "sam3.pt", device="cpu")
    sam._processor = processor
    dets = sam.find({"backbone_out": {}, "original_height": 1200, "original_width": 1600}, "pothole")
    assert len(dets) == expected_n
    assert calls == [((1, 1, 288, 288), (1200, 1600))] * expected_n


def test_no_detection_gives_empty_list(tmp_path, monkeypatch):
    from anno.detect import FLOOR, _processor_class

    model = _fake_sam3_model(torch.float32, all_below_floor=True)
    calls = []
    real_interpolate = torch.nn.functional.interpolate

    def spy_interpolate(*args, **kwargs):
        calls.append(args)
        return real_interpolate(*args, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "interpolate", spy_interpolate)
    sam = Sam3(tmp_path / "sam3.pt", device="cpu")
    sam._processor = _processor_class()(model, device="cpu", confidence_threshold=FLOOR)
    assert sam.find({"backbone_out": {}, "original_height": 1200, "original_width": 1600}, "pothole") == []
    assert calls == []


def test_sam3_load_uses_lazy_mask_processor(tmp_path, monkeypatch):
    ckpt = tmp_path / "sam3.pt"
    ckpt.write_bytes(b"ok")
    _install_fake_sam3(monkeypatch, builder=lambda *a, **kw: object())
    sam = Sam3(ckpt, device="cpu")
    sam.load()
    assert "_forward_grounding" in type(sam._processor).__dict__
