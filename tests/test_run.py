import pytest
from conftest import FakeSam, square_image
from PIL import Image

from anno import run

LINE = "0 0.125000 0.250000 0.050000 0.100000\n"


def label_of(p, name):
    return p.labels / f"{name.rsplit('.', 1)[0]}.txt"


def finds_square(image, phrase):
    box = image.getbbox()
    return [(0.9, box)] if phrase == "pothole" and box else []


@pytest.fixture
def dataset(project):
    for name in ("a.png", "b.png", "c.png"):
        square_image(project.images / name)
    square_image(project.images / "empty.png", square=False)
    return project


def test_label_never_overwrites_and_writes_empty(dataset, capsys):
    dataset.masks.mkdir(parents=True, exist_ok=True)
    dataset.classes_json.write_text('["pothole", "manhole cover"]\n', encoding="utf-8")
    label_of(dataset, "a.png").write_text("keep\n", encoding="utf-8")
    assert run.label(dataset, FakeSam(finds_square), ["pothole", "manhole cover"], threshold=0.4) == 0
    assert label_of(dataset, "a.png").read_text(encoding="utf-8") == "keep\n"
    assert label_of(dataset, "b.png").read_text(encoding="utf-8") == LINE
    assert label_of(dataset, "empty.png").read_text(encoding="utf-8") == ""
    out = capsys.readouterr().out
    assert out.index("Classes: 0 = pothole, 1 = manhole cover") < out.index("1/3 b.png:")
    assert "Labeled images: 3" in out
    assert "  pothole: 2 box" in out
    assert "  manhole cover: 0 box" in out
    assert "Already labeled, left unchanged: 1" in out
    assert "Failed images: 0" in out
    assert "Threshold: 0.40 (change with --threshold)" in out
    assert "Time: " in out


def test_nothing_pending_does_not_load_sam(dataset):
    dataset.masks.mkdir(parents=True, exist_ok=True)
    dataset.classes_json.write_text('["pothole"]\n', encoding="utf-8")
    for name in ("a", "b", "c", "empty"):
        (dataset.labels / f"{name}.txt").write_text("", encoding="utf-8")
    sam = FakeSam(finds_square)
    assert run.label(dataset, sam, ["pothole"]) == 0
    assert sam.loads == 0 and sam.encodes == 0


def test_one_failing_image_does_not_stop_and_is_retried(dataset, capsys):
    Image.new("RGB", (1000, 500), "red").save(dataset.images / "b.png")

    def fail_on_red(image, phrase):
        if image.getpixel((0, 0)) == (255, 0, 0):
            raise RuntimeError("boom")
        return finds_square(image, phrase)

    assert run.label(dataset, FakeSam(fail_on_red), ["pothole"]) == 1
    out = capsys.readouterr().out
    assert "b.png: error: boom" in out
    assert "Failed images: 1\n  b.png\n" in out
    assert label_of(dataset, "c.png").exists() and not label_of(dataset, "b.png").exists()
    assert not (dataset.root / "work/errors").exists()

    sam = FakeSam(finds_square)
    sam.signature = "new"
    assert run.label(dataset, sam, ["pothole"]) == 0
    assert label_of(dataset, "b.png").exists()


def test_damaged_image_file_fails_cleanly_and_others_finish(dataset, capsys):
    (dataset.images / "b.png").write_bytes(b"not a real image")
    assert run.label(dataset, FakeSam(finds_square), ["pothole"]) == 1
    out = capsys.readouterr().out
    assert "b.png: error: cannot identify image file" in out
    assert "Failed images: 1\n  b.png\n" in out
    assert not label_of(dataset, "b.png").exists()
    assert label_of(dataset, "a.png").read_text(encoding="utf-8") == LINE
    assert label_of(dataset, "c.png").read_text(encoding="utf-8") == LINE


@pytest.mark.parametrize("threshold, kept", [(0.4, True), (0.9, True), (0.91, False)])
def test_threshold_decides_which_boxes_are_kept(dataset, threshold, kept):
    assert run.label(dataset, FakeSam(finds_square), ["pothole"], threshold) == 0
    assert label_of(dataset, "a.png").read_text(encoding="utf-8") == (LINE if kept else "")


def test_explicit_threshold_keeps_box_at_0_4(dataset):
    def weak(image, phrase):
        return [(0.4, box) for _, box in finds_square(image, phrase)]

    assert run.label(dataset, FakeSam(weak), ["pothole"], threshold=0.4) == 0
    assert label_of(dataset, "a.png").read_text(encoding="utf-8") == LINE


def test_box_past_image_edge_is_clamped_to_unit_square(dataset):
    def outside(image, phrase):
        if phrase != "pothole" or image.size != (1000, 500):
            return []
        return [(0.9, (-100.0, -50.0, 200.0, 300.0)), (0.9, (800.0, 300.0, 1200.0, 600.0))]

    assert run.label(dataset, FakeSam(outside), ["pothole"]) == 0
    assert label_of(dataset, "a.png").read_text(encoding="utf-8").splitlines() == [
        "0 0.100000 0.300000 0.200000 0.600000",
        "0 0.900000 0.800000 0.200000 0.400000",
    ]


def test_exif_orientation_6_uses_rotated_size(project):
    img = Image.new("RGB", (400, 200), "black")
    exif = Image.Exif()
    exif[274] = 6
    img.save(project.images / "rot.jpg", exif=exif.tobytes())

    def rotated_box(image, phrase):
        return [(0.9, (20.0, 40.0, 100.0, 240.0))] if phrase == "pothole" and image.size == (200, 400) else []

    assert run.label(project, FakeSam(rotated_box), ["pothole"]) == 0
    assert label_of(project, "rot.jpg").read_text(encoding="utf-8") == "0 0.300000 0.350000 0.400000 0.500000\n"


def test_label_created_during_run_is_kept(dataset, capsys):
    def create_midway(image, phrase):
        if not label_of(dataset, "a.png").exists():
            label_of(dataset, "a.png").write_text("concurrent\n", encoding="utf-8")
        return finds_square(image, phrase)

    assert run.label(dataset, FakeSam(create_midway), ["pothole"]) == 0
    assert label_of(dataset, "a.png").read_text(encoding="utf-8") == "concurrent\n"
    out = capsys.readouterr().out
    assert "Already labeled, left unchanged: 1" in out


def test_run_drops_overlapping_box_of_another_class(dataset):
    def overlapping(image, phrase):
        if image.size != (1000, 500):
            return []
        if phrase == "c0":
            return [(0.9, (100.0, 100.0, 200.0, 200.0))]
        return [(0.6, (105.0, 105.0, 205.0, 205.0))]

    assert run.label(dataset, FakeSam(overlapping), ["c0", "c1"]) == 0
    lines = label_of(dataset, "a.png").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 and lines[0].startswith("0 ")


def test_label_writes_exact_class_ids_for_multiple_classes(dataset):
    def two_classes(image, phrase):
        if image.size != (1000, 500):
            return []
        if phrase == "pothole":
            return [(0.7, (100.0, 100.0, 200.0, 200.0))]
        return [(0.9, (500.0, 200.0, 600.0, 300.0))]

    assert run.label(dataset, FakeSam(two_classes), ["pothole", "manhole"]) == 0
    assert label_of(dataset, "a.png").read_text(encoding="utf-8").splitlines() == [
        "1 0.550000 0.500000 0.100000 0.200000",
        "0 0.150000 0.300000 0.100000 0.200000",
    ]


def test_find_objects_matches_anno_sam3_order_and_filtering(dataset):
    def answer(image, phrase):
        if image.size != (1000, 500):
            return []
        if phrase == "a":
            return [(0.9, (10.0, 10.0, 50.0, 50.0)), (0.3, (200.0, 10.0, 240.0, 50.0))]
        return [(0.7, (12.0, 12.0, 52.0, 52.0))]

    found = run.find_objects(dataset, FakeSam(answer), dataset.images / "a.png", ["a", "b"], 0.4)
    assert found == [(0, (0.9, (10.0, 10.0, 50.0, 50.0)))]


def test_run_does_not_decode_the_image_again(dataset, monkeypatch):
    monkeypatch.setattr("anno.run.load_image", lambda path: pytest.fail("decoded twice"))
    assert run.label(dataset, FakeSam(finds_square), ["pothole"]) == 0
    assert label_of(dataset, "a.png").read_text(encoding="utf-8") == LINE

    # When already cached, detect.load_image must not be called either.
    for path in dataset.labels.glob("*.txt"):
        path.unlink()
    monkeypatch.setattr("anno.detect.load_image", lambda path: pytest.fail("decoded when cached"))
    assert run.label(dataset, FakeSam(finds_square), ["pothole"]) == 0


def test_preview_writes_images_only_and_ignores_data_yaml(dataset, capsys):
    def tile_only(image, phrase):
        box = image.getbbox()
        return [(0.9, box)] if phrase == "pothole" and box and image.size != (1000, 500) else []

    assert run.preview(dataset, FakeSam(tile_only), ["pothole"], 2) == 0
    assert sorted(f.name for f in dataset.preview.iterdir()) == ["a.png", "b.png"]
    assert not list(dataset.labels.glob("*.txt"))
    assert not dataset.data_yaml.exists()
    with Image.open(dataset.preview / "a.png") as drawn:
        assert drawn.getpixel((100, 125)) == (230, 40, 40)
    out = capsys.readouterr().out
    assert out.index("Classes: 0 = pothole") < out.index("1/2 a.png:")

    # Existing mismatched data.yaml is neither checked nor rewritten by preview.
    dataset.data_yaml.write_text("names: [something else]\n", encoding="utf-8")
    before = dataset.data_yaml.read_bytes()
    assert run.preview(dataset, FakeSam(tile_only), ["pothole"], 1) == 0
    assert dataset.data_yaml.read_bytes() == before
