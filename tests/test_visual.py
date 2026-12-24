import html
import re
from urllib.parse import unquote

import pytest
from PIL import Image

from anno import visual
from anno.project import claim_classes


def test_visual_renders_masks_optional_boxes_counts_and_quoted_urls(project):
    claim_classes(project, ["pothole", "manhole cover"])
    for name in ("road #1.jpg", "empty.jpg"):
        Image.new("RGB", (200, 100), "gray").save(project.images / name)
    (project.masks / "road #1.txt").write_text(
        "0 0.1 0.2 0.3 0.2 0.3 0.6\n1 0.5 0.2 0.7 0.2 0.7 0.8\n",
        encoding="utf-8",
    )
    (project.masks / "empty.txt").write_text("", encoding="utf-8")
    # Intentionally omit box file for road #1.jpg to verify boxes are optional.

    assert visual.build(project, ["pothole", "manhole cover"]) == 0
    page = (project.visual / "index.html").read_text(encoding="utf-8")

    assert '<html lang="en">' in page
    assert all(char.isascii() for char in page if char.isalpha())
    assert "2 images</h1>" in page
    assert "2 masks, 0 boxes" in page
    assert "No objects" in page
    assert 'title="Open original image"' in page

    # Controls for masks, boxes, each class, and with/without objects filter.
    assert 'value="mask"' in page and 'value="box"' in page
    assert "pothole (1)" in page and "manhole cover (1)" in page
    assert 'value="with"' in page and 'value="without"' in page
    assert "Show masks" in page and "Show boxes" in page
    assert "Images with objects" in page and "Images without objects" in page
    assert "<polygon" in page and "<rect" not in page
    assert 'data-any="2"' in page and 'data-any="0"' in page

    # Special filenames are quoted and resolve from work/visual/.
    urls = re.findall(r'(?:src|href)="([^"]+)"', page)
    assert urls
    for raw_url in urls:
        assert "#" not in raw_url and " " not in raw_url
        decoded = unquote(html.unescape(raw_url))
        assert (project.visual / decoded).resolve().is_file()
    assert "road%20%231.jpg" in page

    # Adding box file draws box outlines too.
    (project.labels / "road #1.txt").write_text("0 0.200000 0.400000 0.200000 0.400000\n", encoding="utf-8")
    assert visual.build(project, ["pothole", "manhole cover"]) == 0
    page2 = (project.visual / "index.html").read_text(encoding="utf-8")
    assert "<rect" in page2
    assert "2 masks, 1 box" in page2


def test_visual_preserves_vietnamese_names(project):
    classes = ["ổ gà"]
    claim_classes(project, classes)
    Image.new("RGB", (100, 100), "gray").save(project.images / "ảnh đường.jpg")
    (project.masks / "ảnh đường.txt").write_text("0 0.1 0.2 0.3 0.2 0.3 0.6\n", encoding="utf-8")

    assert visual.build(project, classes) == 0
    page = (project.visual / "index.html").read_text(encoding="utf-8")
    assert "ổ gà (1)</label>" in page
    assert "<h2>ảnh đường.jpg<span>1 mask, 0 boxes</span>" in page
    assert 'alt="ảnh đường"' in page
    assert "1 image</h1>" in page


def test_visual_without_masks_says_run_anno_mask(project):
    Image.new("RGB", (100, 100), "gray").save(project.images / "a.jpg")
    with pytest.raises(ValueError, match="anno mask"):
        visual.build(project, ["pothole"])


def test_visual_malformed_mask_fails_only_that_image(project, capsys):
    claim_classes(project, ["pothole"])
    for name in ("a.jpg", "bad.jpg"):
        Image.new("RGB", (100, 100), "gray").save(project.images / name)
    (project.masks / "a.txt").write_text("0 0.1 0.2 0.3 0.2 0.3 0.6\n", encoding="utf-8")
    (project.masks / "bad.txt").write_text("0 0.1 0.2\n", encoding="utf-8")
    assert visual.build(project, ["pothole"]) == 1
    assert "bad.txt:1:" in capsys.readouterr().err
    page = (project.visual / "index.html").read_text(encoding="utf-8")
    assert 'id="a"' in page and 'id="bad"' not in page


def test_visual_refuses_class_guard_mismatch(project):
    claim_classes(project, ["pothole"])
    Image.new("RGB", (100, 100), "gray").save(project.images / "a.jpg")
    project.masks.mkdir(parents=True, exist_ok=True)
    (project.masks / "a.txt").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="classes.json"):
        visual.build(project, ["manhole"])


def test_visual_refuses_txt_without_classes_json_and_recovery_works(project, tmp_path):
    import shutil

    Image.new("RGB", (100, 100), "gray").save(project.images / "a.jpg")
    project.masks.mkdir(parents=True, exist_ok=True)
    (project.masks / "a.txt").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="classes.json") as exc:
        visual.build(project, ["pothole"])
    msg = str(exc.value)
    assert "datasets/masks" in msg and "stop any anno mask" in msg
    assert not project.classes_json.exists()

    backup = tmp_path / "old"
    backup.mkdir()
    shutil.move(str(project.masks), str(backup / "masks"))
    shutil.move(str(project.labels), str(backup / "labels"))
    claim_classes(project, ["pothole"])
    (project.masks / "a.txt").write_text("", encoding="utf-8")
    assert visual.build(project, ["pothole"]) == 0
    assert (project.visual / "index.html").is_file()
