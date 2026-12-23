import json
import os
import pickle
import struct
import sys
import types
import zlib

import pytest
import torch
from conftest import FakeSam
from PIL import Image, JpegImagePlugin, PngImagePlugin, WebPImagePlugin

from sam3_find.detect import Sam3, cache_file, image_size, load_image, raw, stamp, write_cache


def test_raw_encodes_once_per_tile_and_caches(project, fake_sam, image_file):
    raw(project, fake_sam, image_file, {"a", "b"})
    assert fake_sam.encodes == 5 and fake_sam.finds == 10
    raw(project, fake_sam, image_file, {"a"})
    assert fake_sam.encodes == 5


def test_raw_offsets_boxes_and_drops_cut_ones(project, image_file):
    # one box well inside every tile, one touching the left edge of every tile
    sam = FakeSam(lambda tile, phrase: [(0.9, (100, 100, 150, 150)), (0.5, (0, 100, 50, 150))])
    out = raw(project, sam, image_file, {"a"})
    two = out["a"]
    assert (0.9, (544, 322, 594, 372)) in two  # offset by the last tile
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
    entries = {"1x1": {"a": [[0.9, [1, 2, 3, 4]]]}, "2x2": {"a": []}}
    write_cache(cache_file(project, image_file, ".json"), [fake_sam.signature, stamp(image_file)], entries)
    assert raw(project, fake_sam, image_file, {"a"}) == {"a": [(0.9, (1, 2, 3, 4))]}
    assert fake_sam.encodes == 0


def test_anno_sam3_literal_cache_json_is_reused_without_encode(project, fake_sam):
    img_path = project.images / "sample.jpg"
    Image.new("RGB", (1000, 500)).save(img_path)
    stat = img_path.stat()
    target = project.root / "work/cache/datasets/sample.jpg.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "key": [fake_sam.signature, [stat.st_size, stat.st_mtime_ns]],
        "entries": {
            "1x1": {"pothole": [[0.9, [1, 2, 3, 4]]], "extra phrase": [[0.8, [5, 6, 7, 8]]]},
            "2x2": {"pothole": [[0.7, [10, 20, 30, 40]]], "extra phrase": []},
        },
    }
    target.write_text(json.dumps(payload), encoding="utf-8")
    assert raw(project, fake_sam, img_path, {"pothole"}) == {
        "pothole": [(0.9, (1, 2, 3, 4)), (0.7, (10, 20, 30, 40))]
    }
    assert fake_sam.encodes == 0 and fake_sam.finds == 0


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
