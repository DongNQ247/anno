import gc
import shutil
import weakref

import pytest
import torch
from conftest import FakeSam, rect_poly, square_image
from PIL import Image

from anno import run
from anno.geometry import Det

OOM_TEXT = "CUDA out of memory. Tried to allocate 2.00 GiB"
BROKEN_TEXT = "CUDA error: out of memory\nSticky error detected"

LINE = "0 0.100000 0.200000 0.150000 0.200000 0.150000 0.300000 0.100000 0.300000\n"


def mask_of(p, name):
    return p.masks / f"{name.rsplit('.', 1)[0]}.txt"


def _det(score, box, poly=None):
    return Det(score, box, rect_poly(box) if poly is None else poly)


def finds_square(image, phrase):
    box = image.getbbox()
    return [_det(0.9, box)] if phrase == "pothole" and box else []


@pytest.fixture
def dataset(project):
    project.masks.mkdir(parents=True, exist_ok=True)
    for name in ("a.png", "b.png", "c.png"):
        square_image(project.images / name)
    square_image(project.images / "empty.png", square=False)
    return project


def test_mask_never_overwrites_and_writes_empty(dataset, capsys):
    dataset.classes_json.write_text('["pothole", "manhole cover"]\n', encoding="utf-8")
    mask_of(dataset, "a.png").write_text("keep\n", encoding="utf-8")
    assert run.mask(dataset, FakeSam(finds_square), ["pothole", "manhole cover"], threshold=0.4) == 0
    assert mask_of(dataset, "a.png").read_text(encoding="utf-8") == "keep\n"
    assert mask_of(dataset, "b.png").read_text(encoding="utf-8") == LINE
    assert mask_of(dataset, "empty.png").read_text(encoding="utf-8") == ""
    out = capsys.readouterr().out
    assert out.index("Classes: 0 = pothole, 1 = manhole cover") < out.index("1/3 b.png:")
    assert "Masked images: 3" in out
    assert "  pothole: 2 mask" in out
    assert "  manhole cover: 0 mask" in out
    assert "Skipped without polygon: 0" in out
    assert "Already masked, left unchanged: 1" in out
    assert "Failed images: 0" in out
    assert "Threshold: 0.40 (change with --threshold)" in out
    assert "Time: " in out


def test_nothing_pending_does_not_load_sam(dataset):
    dataset.classes_json.write_text('["pothole"]\n', encoding="utf-8")
    for name in ("a", "b", "c", "empty"):
        (dataset.masks / f"{name}.txt").write_text("", encoding="utf-8")
    sam = FakeSam(finds_square)
    assert run.mask(dataset, sam, ["pothole"]) == 0
    assert sam.loads == 0 and sam.encodes == 0


def test_one_failing_image_does_not_stop_and_is_retried(dataset, capsys):
    Image.new("RGB", (1000, 500), "red").save(dataset.images / "b.png")

    def fail_on_red(image, phrase):
        if image.getpixel((0, 0)) == (255, 0, 0):
            raise RuntimeError("boom")
        return finds_square(image, phrase)

    assert run.mask(dataset, FakeSam(fail_on_red), ["pothole"]) == 1
    out = capsys.readouterr().out
    assert "b.png: error: boom" in out
    assert "Failed images: 1\n  b.png\n" in out
    assert mask_of(dataset, "c.png").exists() and not mask_of(dataset, "b.png").exists()
    assert not (dataset.root / "work/errors").exists()

    sam = FakeSam(finds_square)
    sam.signature = "new"
    assert run.mask(dataset, sam, ["pothole"]) == 0
    assert mask_of(dataset, "b.png").exists()


def test_damaged_image_file_fails_cleanly_and_others_finish(dataset, capsys):
    (dataset.images / "b.png").write_bytes(b"not a real image")
    assert run.mask(dataset, FakeSam(finds_square), ["pothole"]) == 1
    out = capsys.readouterr().out
    assert "b.png: error: cannot identify image file" in out
    assert "Failed images: 1\n  b.png\n" in out
    assert not mask_of(dataset, "b.png").exists()
    assert mask_of(dataset, "a.png").read_text(encoding="utf-8") == LINE
    assert mask_of(dataset, "c.png").read_text(encoding="utf-8") == LINE


@pytest.mark.parametrize("threshold, kept", [(0.4, True), (0.9, True), (0.91, False)])
def test_threshold_decides_which_masks_are_kept(dataset, threshold, kept):
    assert run.mask(dataset, FakeSam(finds_square), ["pothole"], threshold) == 0
    assert mask_of(dataset, "a.png").read_text(encoding="utf-8") == (LINE if kept else "")


def test_explicit_threshold_keeps_mask_at_0_4(dataset):
    def weak(image, phrase):
        return [Det(0.4, det.box, det.polygon) for det in finds_square(image, phrase)]

    assert run.mask(dataset, FakeSam(weak), ["pothole"], threshold=0.4) == 0
    assert mask_of(dataset, "a.png").read_text(encoding="utf-8") == LINE


def test_detection_without_polygon_still_participates_in_selection_and_is_counted(dataset, capsys):
    def answer(image, phrase):
        if image.size != (1000, 500) or phrase != "pothole":
            return []
        return [
            _det(0.9, (100.0, 100.0, 200.0, 200.0), ()),  # wins merge, but has no polygon -> dropped
            _det(0.8, (105.0, 105.0, 205.0, 205.0)),  # suppressed by the 0.9 box
            _det(0.7, (500.0, 200.0, 600.0, 300.0)),  # kept
        ]

    assert run.mask(dataset, FakeSam(answer), ["pothole"]) == 0
    lines = mask_of(dataset, "a.png").read_text(encoding="utf-8").splitlines()
    assert lines == ["0 0.500000 0.400000 0.600000 0.400000 0.600000 0.600000 0.500000 0.600000"]
    out = capsys.readouterr().out
    assert "Skipped without polygon: 4" in out  # 1 per image across a, b, c, empty
    assert "1 without polygon" in out


def test_polygon_past_image_edge_is_clamped_to_unit_square(dataset):
    def outside(image, phrase):
        if phrase != "pothole" or image.size != (1000, 500):
            return []
        return [
            _det(0.9, (0.0, 0.0, 200.0, 300.0), ((-100.0, -50.0), (200.0, 0.0), (200.0, 300.0))),
            _det(0.9, (800.0, 300.0, 1000.0, 500.0), ((800.0, 300.0), (1200.0, 300.0), (1200.0, 600.0))),
        ]

    assert run.mask(dataset, FakeSam(outside), ["pothole"]) == 0
    assert mask_of(dataset, "a.png").read_text(encoding="utf-8").splitlines() == [
        "0 0.000000 0.000000 0.200000 0.000000 0.200000 0.600000",
        "0 0.800000 0.600000 1.000000 0.600000 1.000000 1.000000",
    ]


def test_exif_orientation_6_uses_rotated_size(project):
    img = Image.new("RGB", (400, 200), "black")
    exif = Image.Exif()
    exif[274] = 6
    img.save(project.images / "rot.jpg", exif=exif.tobytes())

    def rotated_det(image, phrase):
        if phrase != "pothole" or image.size != (200, 400):
            return []
        return [_det(0.9, (20.0, 40.0, 100.0, 240.0))]

    assert run.mask(project, FakeSam(rotated_det), ["pothole"]) == 0
    assert mask_of(project, "rot.jpg").read_text(encoding="utf-8") == (
        "0 0.100000 0.100000 0.500000 0.100000 0.500000 0.600000 0.100000 0.600000\n"
    )


def test_mask_created_during_run_is_kept(dataset, capsys):
    def create_midway(image, phrase):
        if not mask_of(dataset, "a.png").exists():
            mask_of(dataset, "a.png").write_text("concurrent\n", encoding="utf-8")
        return finds_square(image, phrase)

    assert run.mask(dataset, FakeSam(create_midway), ["pothole"]) == 0
    assert mask_of(dataset, "a.png").read_text(encoding="utf-8") == "concurrent\n"
    out = capsys.readouterr().out
    assert "Already masked, left unchanged: 1" in out


def test_run_drops_overlapping_box_of_another_class(dataset):
    def overlapping(image, phrase):
        if image.size != (1000, 500):
            return []
        if phrase == "c0":
            return [_det(0.9, (100.0, 100.0, 200.0, 200.0))]
        return [_det(0.6, (105.0, 105.0, 205.0, 205.0))]

    assert run.mask(dataset, FakeSam(overlapping), ["c0", "c1"]) == 0
    lines = mask_of(dataset, "a.png").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 and lines[0].startswith("0 ")


def test_mask_writes_exact_class_ids_for_multiple_classes(dataset):
    def two_classes(image, phrase):
        if image.size != (1000, 500):
            return []
        if phrase == "pothole":
            return [_det(0.7, (100.0, 100.0, 200.0, 200.0))]
        return [_det(0.9, (500.0, 200.0, 600.0, 300.0))]

    assert run.mask(dataset, FakeSam(two_classes), ["pothole", "manhole"]) == 0
    assert mask_of(dataset, "a.png").read_text(encoding="utf-8").splitlines() == [
        "1 0.500000 0.400000 0.600000 0.400000 0.600000 0.600000 0.500000 0.600000",
        "0 0.100000 0.200000 0.200000 0.200000 0.200000 0.400000 0.100000 0.400000",
    ]


def test_find_objects_matches_anno_sam3_order_and_filtering(dataset):
    def answer(image, phrase):
        if image.size != (1000, 500):
            return []
        if phrase == "a":
            return [_det(0.9, (10.0, 10.0, 50.0, 50.0)), _det(0.3, (200.0, 10.0, 240.0, 50.0))]
        return [_det(0.7, (12.0, 12.0, 52.0, 52.0))]

    found = run.find_objects(dataset, FakeSam(answer), dataset.images / "a.png", ["a", "b"], 0.4)
    assert found == [(0, _det(0.9, (10.0, 10.0, 50.0, 50.0)))]


def test_run_does_not_decode_the_image_again(dataset, monkeypatch):
    monkeypatch.setattr("anno.run.load_image", lambda path: pytest.fail("decoded twice"))
    assert run.mask(dataset, FakeSam(finds_square), ["pothole"]) == 0
    assert mask_of(dataset, "a.png").read_text(encoding="utf-8") == LINE

    # When already cached, detect.load_image must not be called either.
    for path in dataset.masks.glob("*.txt"):
        path.unlink()
    monkeypatch.setattr("anno.detect.load_image", lambda path: pytest.fail("decoded when cached"))
    assert run.mask(dataset, FakeSam(finds_square), ["pothole"]) == 0


def test_interrupted_mask_write_leaves_no_partial_file_and_resumes(dataset):
    calls = 0

    def fail_on_b(image, phrase):
        nonlocal calls
        calls += 1
        if calls == 6:  # during b.png
            raise KeyboardInterrupt()
        return finds_square(image, phrase)

    with pytest.raises(KeyboardInterrupt):
        run.mask(dataset, FakeSam(fail_on_b), ["pothole"])
    assert mask_of(dataset, "a.png").exists()
    assert not mask_of(dataset, "b.png").exists()
    assert [f.name for f in dataset.masks.iterdir() if f.name.endswith(".tmp")] == []

    # Resuming finishes b, c, empty without overwriting a.
    assert run.mask(dataset, FakeSam(finds_square), ["pothole"]) == 0
    for name in ("a.png", "b.png", "c.png", "empty.png"):
        assert mask_of(dataset, name).exists()


def test_mask_stops_when_classes_replaced_mid_inference(dataset, tmp_path):
    import shutil

    calls = 0

    def swap_during_first(image, phrase):
        nonlocal calls
        calls += 1
        if calls == 1:
            backup = tmp_path / "old"
            backup.mkdir()
            shutil.move(str(dataset.masks), str(backup / "masks"))
            shutil.move(str(dataset.labels), str(backup / "labels"))
            dataset.masks.mkdir(parents=True)
            dataset.classes_json.write_text('["manhole"]\n', encoding="utf-8")
        return finds_square(image, phrase)

    with pytest.raises(ValueError) as exc:
        run.mask(dataset, FakeSam(swap_during_first), ["pothole"])
    msg = str(exc.value)
    assert "pothole" in msg and "manhole" in msg
    assert "stop any anno mask that is still running" in msg
    assert sorted(f.name for f in dataset.masks.iterdir()) == ["classes.json"]
    assert calls == 5  # only first image's 5 tiles ran


def test_mask_stops_when_classes_json_removed_mid_inference(dataset):
    def delete_marker(image, phrase):
        if dataset.classes_json.exists():
            dataset.classes_json.unlink()
        return finds_square(image, phrase)

    with pytest.raises(ValueError) as exc:
        run.mask(dataset, FakeSam(delete_marker), ["pothole"])
    msg = str(exc.value)
    assert "classes.json" in msg and "stop any anno mask that is still running" in msg
    assert not list(dataset.masks.glob("*.txt"))


def test_preview_draws_mask_and_box_and_ignores_data_yaml(dataset, capsys):
    def tile_only(image, phrase):
        box = image.getbbox()
        return [_det(0.9, box)] if phrase == "pothole" and box and image.size != (1000, 500) else []

    assert run.preview(dataset, FakeSam(tile_only), ["pothole"], 2) == 0
    assert sorted(f.name for f in dataset.preview.iterdir()) == ["a.png", "b.png"]
    assert not list(dataset.masks.glob("*.txt"))
    assert not list(dataset.labels.glob("*.txt"))
    assert not dataset.data_yaml.exists()
    assert not dataset.classes_json.exists()
    with Image.open(dataset.preview / "a.png") as drawn:
        # Box outline is solid red.
        assert drawn.getpixel((100, 125)) == (230, 40, 40)
        # Interior pixel is semi-transparent red blended over white (not pure white, not solid red).
        r, g, b = drawn.getpixel((125, 125))
        assert r > g == b and 0 < g < 255
    out = capsys.readouterr().out
    assert out.index("Classes: 0 = pothole") < out.index("1/2 a.png:")

    # Existing mismatched data.yaml is neither checked nor rewritten by preview.
    dataset.data_yaml.write_text("names: [something else]\n", encoding="utf-8")
    before = dataset.data_yaml.read_bytes()
    assert run.preview(dataset, FakeSam(tile_only), ["pothole"], 1) == 0
    assert dataset.data_yaml.read_bytes() == before


def _mask_stop_text(name: str, detail: str, done: int, total: int) -> str:
    return (
        f"CUDA stopped working at {name} ({detail}). {done} of {total} images have a mask. "
        f"Run anno mask again to continue. If it stops at {name} again, move that image out of datasets/images."
    )


def _preview_stop_text(name: str, detail: str, saved: int, total: int) -> str:
    return (
        f"CUDA stopped working at {name} ({detail}). {saved} of {total} previews were saved. "
        f"Run anno preview again. If it stops at {name} again, move that image out of datasets/images."
    )


@pytest.mark.parametrize(
    "error, detail",
    [
        (torch.AcceleratorError(BROKEN_TEXT), "CUDA error: out of memory"),
        (RuntimeError(BROKEN_TEXT), "CUDA error: out of memory"),
        (torch.AcceleratorError("device lost"), "device lost"),
    ],
)
def test_broken_cuda_stops_at_once(dataset, error, detail):
    class BrokenSam(FakeSam):
        def encode(self, image):
            self.encodes += 1
            raise error

    sam = BrokenSam(finds_square)
    with pytest.raises(run.CudaBrokenError) as exc:
        run.mask(dataset, sam, ["pothole"])
    assert sam.encodes == 1
    assert not list(dataset.masks.glob("*.txt"))
    assert str(exc.value) == _mask_stop_text("a.png", detail, 0, 4)


def test_run_again_after_broken_cuda_continues(dataset):
    class FailOnSixthEncode(FakeSam):
        def encode(self, image):
            self.encodes += 1
            if self.encodes == 6:
                raise torch.AcceleratorError(BROKEN_TEXT)
            return image

    with pytest.raises(run.CudaBrokenError) as exc:
        run.mask(dataset, FailOnSixthEncode(finds_square), ["pothole"])
    assert str(exc.value) == _mask_stop_text("b.png", "CUDA error: out of memory", 1, 4)
    a_before = mask_of(dataset, "a.png").read_bytes()
    a_mtime = mask_of(dataset, "a.png").stat().st_mtime_ns

    with pytest.raises(run.CudaBrokenError) as exc:
        run.mask(dataset, FailOnSixthEncode(finds_square), ["pothole"])
    assert str(exc.value) == _mask_stop_text("c.png", "CUDA error: out of memory", 2, 4)

    resumed = FakeSam(finds_square)
    assert run.mask(dataset, resumed, ["pothole"]) == 0
    for name in ("a.png", "b.png", "c.png", "empty.png"):
        assert mask_of(dataset, name).exists()
    assert mask_of(dataset, "a.png").read_bytes() == a_before
    assert mask_of(dataset, "a.png").stat().st_mtime_ns == a_mtime


def test_moving_the_bad_image_out_lets_the_run_finish(dataset, tmp_path):
    Image.new("RGB", (1000, 500), "red").save(dataset.images / "b.png")

    class FailOnRed(FakeSam):
        def encode(self, image):
            self.encodes += 1
            if image.getpixel((0, 0)) == (255, 0, 0):
                raise torch.AcceleratorError(BROKEN_TEXT)
            return image

    with pytest.raises(run.CudaBrokenError) as exc:
        run.mask(dataset, FailOnRed(finds_square), ["pothole"])
    assert str(exc.value) == _mask_stop_text("b.png", "CUDA error: out of memory", 1, 4)

    moved = tmp_path / "b.png"
    shutil.move(str(dataset.images / "b.png"), str(moved))
    assert run.mask(dataset, FailOnRed(finds_square), ["pothole"]) == 0
    assert sorted(p.name for p in dataset.masks.glob("*.txt")) == ["a.txt", "c.txt", "empty.txt"]


def test_out_of_memory_once_is_retried(dataset, capsys):
    def oom_once(image, phrase):
        if sam.frees == 0:
            raise torch.OutOfMemoryError(OOM_TEXT)
        return finds_square(image, phrase)

    sam = FakeSam(oom_once)
    assert run.mask(dataset, sam, ["pothole"]) == 0
    assert sam.frees == 1
    assert mask_of(dataset, "a.png").read_text(encoding="utf-8") == LINE
    out = capsys.readouterr().out
    assert "Failed images: 0" in out


def test_out_of_memory_twice_fails_only_that_image(dataset, capsys):
    Image.new("RGB", (1000, 500), "red").save(dataset.images / "a.png")

    def always_oom_on_red(image, phrase):
        if image.getpixel((0, 0)) == (255, 0, 0):
            raise torch.OutOfMemoryError(OOM_TEXT)
        return finds_square(image, phrase)

    sam = FakeSam(always_oom_on_red)
    assert run.mask(dataset, sam, ["pothole"]) == 1
    assert sam.frees == 1
    assert not mask_of(dataset, "a.png").exists()
    for name in ("b.png", "c.png", "empty.png"):
        assert mask_of(dataset, name).exists()
    out = capsys.readouterr().out
    assert "Failed images: 1\n  a.png\n" in out


def test_failed_frames_are_released_before_memory_is_freed(dataset):
    class Holder:
        pass

    refs = []
    released_when_freed = []

    class RecordingSam(FakeSam):
        def find(self, state, phrase):
            self.finds += 1
            if self.frees == 0:
                local_tensor = Holder()
                refs.append(weakref.ref(local_tensor))
                raise torch.OutOfMemoryError(OOM_TEXT)
            return finds_square(state, phrase)

        def free_memory(self):
            self.frees += 1
            gc.collect()
            released_when_freed.append(refs[-1]() is None)

    sam = RecordingSam()
    assert run.mask(dataset, sam, ["pothole"]) == 0
    assert sam.frees == 1
    assert released_when_freed == [True]


def test_cuda_breaking_during_retry_stops(dataset):
    def oom_then_broken(image, phrase):
        if sam.frees == 0:
            raise torch.OutOfMemoryError(OOM_TEXT)
        raise torch.AcceleratorError(BROKEN_TEXT)

    sam = FakeSam(oom_then_broken)
    with pytest.raises(run.CudaBrokenError) as exc:
        run.mask(dataset, sam, ["pothole"])
    assert sam.frees == 1
    assert sam.encodes == 2  # a.png encoded once before OOM, once during retry; b.png never encoded
    assert not list(dataset.masks.glob("*.txt"))
    assert str(exc.value) == _mask_stop_text("a.png", "CUDA error: out of memory", 0, 4)


def test_cuda_breaking_while_freeing_stops(dataset):
    class BrokenOnFreeSam(FakeSam):
        def find(self, state, phrase):
            self.finds += 1
            raise torch.OutOfMemoryError(OOM_TEXT)

        def free_memory(self):
            self.frees += 1
            raise torch.AcceleratorError(BROKEN_TEXT)

    sam = BrokenOnFreeSam()
    with pytest.raises(run.CudaBrokenError) as exc:
        run.mask(dataset, sam, ["pothole"])
    assert sam.frees == 1
    assert sam.encodes == 1
    assert not list(dataset.masks.glob("*.txt"))
    assert str(exc.value) == _mask_stop_text("a.png", "CUDA error: out of memory", 0, 4)


def test_preview_stops_on_broken_cuda(dataset):
    class FailOnB(FakeSam):
        def encode(self, image):
            self.encodes += 1
            if self.encodes == 6:
                raise torch.AcceleratorError(BROKEN_TEXT)
            return image

    with pytest.raises(run.CudaBrokenError) as exc:
        run.preview(dataset, FailOnB(finds_square), ["pothole"], 4)
    assert str(exc.value) == _preview_stop_text("b.png", "CUDA error: out of memory", 1, 4)
    assert (dataset.preview / "a.png").exists()
    assert not (dataset.preview / "c.png").exists()
