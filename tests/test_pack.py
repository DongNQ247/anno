import zipfile

import pytest
from PIL import Image

from anno import pack
from anno.project import claim_classes


def _setup_images(project, names):
    for name in names:
        Image.new("RGB", (100, 80), "gray").save(project.images / name)


def test_zip_packs_images_labels_and_exact_data_yaml_and_leaves_out_unlabeled(project, capsys):
    yaml_bytes = b"# keep comment\nnames:\n  0: pothole\n"
    project.data_yaml.write_bytes(yaml_bytes)
    claim_classes(project, ["pothole"])
    _setup_images(project, ("a.jpg", "b.png", "unlabeled.jpg"))
    label_a = b"0 0.500000 0.500000 0.200000 0.200000\n"
    label_b = b""
    (project.labels / "a.txt").write_bytes(label_a)
    (project.labels / "b.txt").write_bytes(label_b)

    assert pack.build(project, ["pothole"]) == 0
    with zipfile.ZipFile(project.zip_path) as zf:
        assert sorted(zf.namelist()) == [
            "data.yaml",
            "images/a.jpg",
            "images/b.png",
            "labels/a.txt",
            "labels/b.txt",
        ]
        assert zf.read("data.yaml") == yaml_bytes
        assert zf.read("labels/a.txt") == label_a
        assert zf.read("labels/b.txt") == label_b
        assert zf.read("images/a.jpg") == (project.images / "a.jpg").read_bytes()
    out = capsys.readouterr().out
    assert "2 images" in out and "1" in out


def test_zip_mask_packs_polygons_and_excludes_classes_json(project):
    yaml_bytes = b"names: [pothole]\n"
    project.data_yaml.write_bytes(yaml_bytes)
    claim_classes(project, ["pothole"])
    _setup_images(project, ("a.jpg", "unmasked.jpg"))
    poly = b"0 0.100000 0.200000 0.300000 0.200000 0.300000 0.600000\n"
    (project.masks / "a.txt").write_bytes(poly)
    (project.labels / "a.txt").write_bytes(b"should not pack\n")

    assert pack.build(project, ["pothole"], masks=True) == 0
    with zipfile.ZipFile(project.zip_path) as zf:
        names = sorted(zf.namelist())
        assert names == ["data.yaml", "images/a.jpg", "labels/a.txt"]
        assert zf.read("labels/a.txt") == poly
        assert all("classes.json" not in name for name in names)


def test_zip_nothing_to_pack_is_error(project):
    project.data_yaml.write_text("names: [pothole]\n", encoding="utf-8")
    _setup_images(project, ("a.jpg",))
    with pytest.raises(ValueError, match="nothing to pack"):
        pack.build(project, ["pothole"])
    assert not project.zip_path.exists()


def test_zip_failure_keeps_previous_zip(project, monkeypatch):
    project.data_yaml.write_text("names: [pothole]\n", encoding="utf-8")
    claim_classes(project, ["pothole"])
    _setup_images(project, ("a.jpg", "b.jpg"))
    (project.labels / "a.txt").write_text("", encoding="utf-8")
    (project.labels / "b.txt").write_text("", encoding="utf-8")

    project.zip_path.write_bytes(b"old-zip-contents")
    real_write = zipfile.ZipFile.write
    calls = 0

    def fail_on_second(self, filename, arcname=None, compress_type=None, compresslevel=None):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise OSError("disk full")
        return real_write(self, filename, arcname, compress_type, compresslevel)

    monkeypatch.setattr(zipfile.ZipFile, "write", fail_on_second)
    with pytest.raises(OSError, match="disk full"):
        pack.build(project, ["pothole"])
    assert project.zip_path.read_bytes() == b"old-zip-contents"
    assert [f.name for f in project.root.iterdir() if f.name.endswith(".tmp")] == []


def test_zip_refuses_class_guard_mismatch(project):
    project.data_yaml.write_text("names: [pothole]\n", encoding="utf-8")
    claim_classes(project, ["manhole"])
    _setup_images(project, ("a.jpg",))
    (project.labels / "a.txt").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="classes.json"):
        pack.build(project, ["pothole"])
    assert not project.zip_path.exists()


@pytest.mark.parametrize("masks", [False, True])
def test_zip_refuses_txt_without_classes_json_and_recovery_works(project, tmp_path, masks):
    import shutil

    project.data_yaml.write_text("names: [pothole]\n", encoding="utf-8")
    _setup_images(project, ("a.jpg",))
    target_dir = project.masks if masks else project.labels
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "a.txt").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="classes.json") as exc:
        pack.build(project, ["pothole"], masks=masks)
    msg = str(exc.value)
    assert ("datasets/masks" if masks else "datasets/labels") in msg
    assert "stop any anno mask" in msg
    assert not project.classes_json.exists()

    backup = tmp_path / "old"
    backup.mkdir()
    if project.masks.exists():
        shutil.move(str(project.masks), str(backup / "masks"))
    if project.labels.exists():
        shutil.move(str(project.labels), str(backup / "labels"))
    claim_classes(project, ["pothole"])
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "a.txt").write_text("", encoding="utf-8")
    assert pack.build(project, ["pothole"], masks=masks) == 0
    assert project.zip_path.is_file()


@pytest.mark.parametrize(
    "masks, content, expected_line",
    [
        (False, "0 0.5 0.5 0.2\n", "a.txt:1:"),
        (False, "0 0.5 0.5 0.2 0.2\n2 0.5 0.5 0.2 0.2\n", "a.txt:2:"),
        (True, "0 0.1 0.2 0.3 0.2\n", "a.txt:1:"),
        (True, "0 0.2 0.1 0.2 0.5 0.2 0.8\n", "a.txt:1:"),
        (True, "1 0.1 0.2 0.3 0.2 0.3 0.6\n", "a.txt:1:"),
    ],
)
def test_zip_validates_files_before_writing_and_keeps_previous_zip(project, masks, content, expected_line):
    project.data_yaml.write_text("names: [pothole]\n", encoding="utf-8")
    claim_classes(project, ["pothole"])
    _setup_images(project, ("a.jpg", "empty.jpg"))
    target_dir = project.masks if masks else project.labels
    (target_dir / "a.txt").write_text(content, encoding="utf-8")
    (target_dir / "empty.txt").write_text("", encoding="utf-8")
    project.zip_path.write_bytes(b"old-zip")

    with pytest.raises(ValueError) as exc:
        pack.build(project, ["pothole"], masks=masks)
    assert expected_line in str(exc.value)
    assert project.zip_path.read_bytes() == b"old-zip"
    assert [f.name for f in project.root.iterdir() if f.name.endswith(".tmp")] == []
