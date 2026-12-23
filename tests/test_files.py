import os

import pytest

from sam3_find import files


def test_write_replaces_and_creates_parents(tmp_path):
    target = tmp_path / "sub/a.txt"
    files.write(target, "one")
    files.write(target, "two")
    assert target.read_text(encoding="utf-8") == "two"
    assert [p.name for p in target.parent.iterdir()] == ["a.txt"]


def test_write_new_keeps_existing_and_returns_false(tmp_path):
    target = tmp_path / "x.txt"
    assert files.write_new(target, "one") is True
    assert files.write_new(target, "two") is False
    assert target.read_text(encoding="utf-8") == "one"
    assert [p.name for p in tmp_path.iterdir()] == ["x.txt"]


def test_no_tmp_file_left_after_failed_write(tmp_path, monkeypatch):
    def fail_replace(src, dst):
        raise OSError("disk full")

    def fail_link(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(OSError, match="disk full"):
        files.write(tmp_path / "a.txt", "one")
    assert list(tmp_path.iterdir()) == []

    monkeypatch.setattr(os, "link", fail_link)
    with pytest.raises(OSError, match="disk full"):
        files.write_new(tmp_path / "b.txt", "one")
    assert list(tmp_path.iterdir()) == []


def test_images_rejects_duplicate_stem(tmp_path):
    (tmp_path / "a.jpg").touch()
    (tmp_path / "a.png").touch()
    with pytest.raises(ValueError, match=r"a\.jpg.*a\.png"):
        files.images(tmp_path)


def test_images_and_label(tmp_path):
    (tmp_path / "b.PNG").touch()
    (tmp_path / "a.jpg").touch()
    (tmp_path / "notes.txt").touch()
    assert [p.name for p in files.images(tmp_path)] == ["a.jpg", "b.PNG"]
    assert files.label(tmp_path / "labels", "photo.jpg") == tmp_path / "labels/photo.txt"
