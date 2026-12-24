import html
import importlib.util
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote

import pytest
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
TOOLS = REPO / "tools"


def _load_tool(name: str):
    if str(TOOLS) not in sys.path:
        sys.path.insert(0, str(TOOLS))
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _make_sample(tmp_path: Path):
    proj = tmp_path / "proj"
    truth = tmp_path / "truth"
    for folder in (proj / "datasets/images", proj / "datasets/labels", truth / "labels"):
        folder.mkdir(parents=True)
    # Deliberately reversed class ids compared to truth, plus an ignored class in truth.
    (proj / "datasets/data.yaml").write_text("names: [drain, pothole]\n", encoding="utf-8")
    (truth / "data.yaml").write_text("names: {0: pothole, 1: drain, 2: unsure}\n", encoding="utf-8")

    for name in ("a.jpg", "b.jpg", "unlabeled.jpg"):
        Image.new("RGB", (200, 100), "gray").save(proj / "datasets/images" / name)

    # a.jpg:
    # - pothole (proj 1, truth 0): 2 preds near truth (only 1 tp, 1 fp), 1 pred on unsure (ignored)
    # - drain (proj 0, truth 1): 1 miss in truth
    (truth / "labels/a.txt").write_text(
        "0 0.25 0.50 0.20 0.40\n"  # pothole (30, 30, 70, 70)
        "1 0.80 0.50 0.10 0.20\n"  # drain (150, 40, 170, 60)
        "2 0.55 0.50 0.20 0.40\n",  # unsure (90, 30, 130, 70)
        encoding="utf-8",
    )
    (proj / "datasets/labels/a.txt").write_text(
        "1 0.25 0.50 0.20 0.40\n"  # tp pothole
        "1 0.26 0.50 0.20 0.40\n"  # duplicate -> fp pothole
        "1 0.55 0.50 0.20 0.40\n",  # overlaps unsure -> ignored
        encoding="utf-8",
    )

    # b.jpg: truth pothole as a polygon; pred matches it.
    (truth / "labels/b.txt").write_text(
        "0 0.10 0.20 0.30 0.20 0.30 0.60 0.10 0.60\n",  # polygon -> (20, 20, 60, 60)
        encoding="utf-8",
    )
    (proj / "datasets/labels/b.txt").write_text(
        "1 0.20 0.40 0.20 0.40\n",  # exact box for polygon -> tp pothole
        encoding="utf-8",
    )
    return proj, truth


def test_score_matches_by_name_handles_polygons_and_ignore(tmp_path):
    score = _load_tool("score")
    proj, truth = _make_sample(tmp_path)

    result = score.evaluate(proj, truth, ignore=["unsure"])
    assert result["labeled"] == 2 and result["total_images"] == 3
    by_name = {row["name"]: row for row in result["classes"]}
    assert by_name["pothole"] == {"name": "pothole", "objects": 2, "tp": 2, "fp": 1, "ign": 1, "miss": 0}
    assert by_name["drain"] == {"name": "drain", "objects": 1, "tp": 0, "fp": 0, "ign": 0, "miss": 1}


def test_score_cli_prints_labeled_count_and_rejects_missing_class(tmp_path, capsys):
    score = _load_tool("score")
    proj, truth = _make_sample(tmp_path)
    assert score.main([str(proj), str(truth), "--ignore", "unsure"]) == 0
    out = capsys.readouterr().out
    assert "2/3 images labeled" in out
    assert "pothole" in out and "objects   2" in out and "tp   2" in out and "fp   1" in out
    assert "drain" in out and "objects   1" in out and "tp   0" in out and "fp   0" in out

    (proj / "datasets/data.yaml").write_text("names: [nonexistent]\n", encoding="utf-8")
    assert score.main([str(proj), str(truth)]) == 1
    err = capsys.readouterr().err
    assert "nonexistent" in err and "data.yaml" in err


def test_score_cli_rejects_missing_ignore_class(tmp_path, capsys):
    score = _load_tool("score")
    proj, truth = _make_sample(tmp_path)
    assert score.main([str(proj), str(truth), "--ignore", "ghost"]) == 1
    assert "ghost" in capsys.readouterr().err


def test_read_labels_reads_polygon_and_rejects_bad_line(tmp_path):
    score = _load_tool("score")
    label = tmp_path / "x.txt"
    label.write_text("0 0.1 0.2 0.3 0.2 0.3 0.6 0.1 0.6\n", encoding="utf-8")
    boxes = score.read_labels(label, (200, 100), {0: "pothole"})
    assert len(boxes) == 1
    cls, box = boxes[0]
    assert cls == 0 and box == pytest.approx((20.0, 20.0, 60.0, 60.0))

    label.write_text("0 0.1 0.2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="x.txt"):
        score.read_labels(label, (200, 100), {0: "pothole"})

    label.write_text("5 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="class 5"):
        score.read_labels(label, (200, 100), {0: "pothole"})


def test_visualize_totals_match_score_and_has_no_fixed_paths(tmp_path):
    score = _load_tool("score")
    proj, truth = _make_sample(tmp_path)
    out_dir = tmp_path / "viz"

    # Run as a real script to verify tools/score.py import works directly from CLI.
    proc = subprocess.run(
        [sys.executable, str(TOOLS / "visualize.py"), str(proj), str(truth), str(out_dir), "--ignore", "unsure"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    page = (out_dir / "index.html").read_text(encoding="utf-8")
    assert '<html lang="en">' in page
    assert all(char.isascii() for char in page if char.isalpha())
    assert "2 images</h1>" in page
    assert "IoU threshold 0.5" in page
    assert "1 correct box, 1 wrong box, 1 ignored box, 1 missed box" in page
    assert 'title="Open original image"' in page
    result = score.evaluate(proj, truth, ignore=["unsure"])
    expected = {k: sum(row[k] for row in result["classes"]) for k in ("tp", "fp", "ign", "miss")}
    labels = {"tp": "Correct", "fp": "Wrong", "ign": "Ignored", "miss": "Missed"}
    for key, text in labels.items():
        match = re.search(rf"{re.escape(text)} \((\d+)\)", page)
        assert match is not None, f"missing counter for {text}"
        assert int(match.group(1)) == expected[key]

    assert "../test/" not in page
    assert (out_dir / "img/a.jpg").is_file() and (out_dir / "img/b.jpg").is_file()
    assert not (out_dir / "img/unlabeled.jpg").exists()
    assert len(list((out_dir / "crop").glob("*.jpg"))) == sum(expected.values())
    # Relative link to the original image resolves.
    hrefs = re.findall(r'class="full" href="([^"]+)"', page)
    assert len(hrefs) == 2 and all((out_dir / h).resolve().is_file() for h in hrefs)


def test_visualize_quotes_special_filenames_in_urls(tmp_path):
    proj = tmp_path / "proj"
    truth = tmp_path / "truth"
    out_dir = tmp_path / "viz"
    for folder in (proj / "datasets/images", proj / "datasets/labels", truth / "labels"):
        folder.mkdir(parents=True)
    (proj / "datasets/data.yaml").write_text("names: [ổ gà]\n", encoding="utf-8")
    (truth / "data.yaml").write_text("names: [ổ gà]\n", encoding="utf-8")
    names = ("road #1.jpg", "ảnh đường%c.jpg")
    for name in names:
        Image.new("RGB", (200, 100), "gray").save(proj / "datasets/images" / name)
        stem = Path(name).stem
        (truth / "labels" / f"{stem}.txt").write_text("0 0.5 0.5 0.2 0.4\n", encoding="utf-8")
        (proj / "datasets/labels" / f"{stem}.txt").write_text("0 0.5 0.5 0.2 0.4\n", encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, str(TOOLS / "visualize.py"), str(proj), str(truth), str(out_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    page = (out_dir / "index.html").read_text(encoding="utf-8")
    assert "<h2>ảnh đường%c<span>" in page
    assert 'alt="ảnh đường%c"' in page
    assert "<br>ổ gà</figcaption>" in page
    urls = re.findall(r'(?:src|href)="([^"]+)"', page)
    assert len(urls) == 6  # 2 full originals + 2 resized images + 2 crops
    for raw_url in urls:
        decoded = unquote(html.unescape(raw_url))
        assert "#" not in raw_url and " " not in raw_url
        assert (out_dir / decoded).resolve().is_file(), f"broken URL {raw_url!r} -> {decoded!r}"
    assert "road%20%231.jpg" in page
    assert "%E1%BA%A3nh%20%C4%91%C6%B0%E1%BB%9Dng%25c.jpg" in page
