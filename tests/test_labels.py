import pytest

from anno.geometry import Det
from anno.labels import box, read_masks, write_masks
from anno.project import claim_classes


def test_write_masks_formats_six_decimals_and_clamps():
    dets = [
        (1, Det(0.9, (0, 0, 100, 100), ((-50.0, -25.0), (200.0, 100.0), (200.0, 300.0)))),
        (0, Det(0.8, (0, 0, 100, 100), ((100.0, 100.0), (200.0, 100.0), (200.0, 200.0)))),
    ]
    assert write_masks(dets, (1000, 500)) == (
        "1 0.000000 0.000000 0.200000 0.200000 0.200000 0.600000\n"
        "0 0.100000 0.200000 0.200000 0.200000 0.200000 0.400000\n"
    )
    assert write_masks([], (1000, 500)) == ""


def test_write_masks_rejects_fewer_than_three_points():
    with pytest.raises(ValueError, match="3 points"):
        write_masks([(0, Det(0.9, (0, 0, 10, 10), ((1.0, 2.0), (3.0, 4.0))))], (100, 100))


def test_read_masks_valid_and_skips_blank_lines(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text(
        "\n0 0.1 0.2 0.3 0.2 0.3 0.6\n\n1 0.0 0.0 1.0 0.0 1.0 1.0 0.0 1.0\n",
        encoding="utf-8",
    )
    assert read_masks(path, 2) == [
        (0, [(0.1, 0.2), (0.3, 0.2), (0.3, 0.6)]),
        (1, [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]),
    ]


@pytest.mark.parametrize(
    "content, expected_line, reason",
    [
        ("abc 0.1 0.2 0.3 0.2 0.3 0.6\n", ":1:", "class"),
        ("2 0.1 0.2 0.3 0.2 0.3 0.6\n", ":1:", "class"),
        ("-1 0.1 0.2 0.3 0.2 0.3 0.6\n", ":1:", "class"),
        ("0 0.1 0.2 0.3 0.2\n", ":1:", "3"),
        ("0 0.1 0.2 0.3 0.2 0.3\n", ":1:", "3"),
        ("0 0.1 0.2 0.3 0.2 0.3 0.6\n0 0.1 bad 0.3 0.2 0.3 0.6\n", ":2:", "number"),
        ("0 0.1 0.2 nan 0.2 0.3 0.6\n", ":1:", "between 0 and 1"),
        ("0 0.1 0.2 inf 0.2 0.3 0.6\n", ":1:", "between 0 and 1"),
        ("0 0.1 0.2 1.5 0.2 0.3 0.6\n", ":1:", "between 0 and 1"),
        ("0 -0.1 0.2 0.3 0.2 0.3 0.6\n", ":1:", "between 0 and 1"),
        ("0 0.2 0.1 0.2 0.5 0.2 0.8\n", ":1:", "width or height"),
        ("0 0.1 0.4 0.5 0.4 0.8 0.4\n", ":1:", "width or height"),
    ],
)
def test_read_masks_reports_file_line_and_reason(tmp_path, content, expected_line, reason):
    path = tmp_path / "broken.txt"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError) as exc:
        read_masks(path, 2)
    msg = str(exc.value)
    assert "broken.txt" in msg and expected_line in msg and reason in msg


def test_box_converts_polygon_and_empty_mask(project, capsys):
    project.masks.mkdir(parents=True, exist_ok=True)
    claim_classes(project, ["pothole", "manhole"])
    (project.masks / "a.txt").write_text("0 0.1 0.2 0.3 0.2 0.3 0.6\n1 0.5 0.2 0.7 0.2 0.6 0.4\n", encoding="utf-8")
    (project.masks / "empty.txt").write_text("", encoding="utf-8")

    assert box(project, ["pothole", "manhole"]) == 0
    assert (project.labels / "a.txt").read_text(encoding="utf-8") == (
        "0 0.200000 0.400000 0.200000 0.400000\n"
        "1 0.600000 0.300000 0.200000 0.200000\n"
    )
    assert (project.labels / "empty.txt").read_text(encoding="utf-8") == ""
    out = capsys.readouterr().out
    assert "Boxed images: 2" in out
    assert "  pothole: 1 box" in out
    assert "  manhole: 1 box" in out


def test_box_keeps_edited_label_warns_when_older_and_force_rewrites(project, capsys):
    import os

    project.masks.mkdir(parents=True, exist_ok=True)
    claim_classes(project, ["pothole"])
    mask_file = project.masks / "a.txt"
    label_file = project.labels / "a.txt"
    mask_file.write_text("0 0.1 0.2 0.3 0.2 0.3 0.6\n", encoding="utf-8")
    label_file.write_text("edited\n", encoding="utf-8")
    os.utime(label_file, (1_000_000, 1_000_000))
    os.utime(mask_file, (2_000_000, 2_000_000))

    assert box(project, ["pothole"], force=False) == 0
    assert label_file.read_text(encoding="utf-8") == "edited\n"
    out = capsys.readouterr().out
    assert "Already boxed, left unchanged: 1" in out
    assert "1" in out and "older than" in out.lower() and "--force" in out

    assert box(project, ["pothole"], force=True) == 0
    assert label_file.read_text(encoding="utf-8") == "0 0.200000 0.400000 0.200000 0.400000\n"


def test_box_without_masks_says_run_anno_mask_and_recovery_works(project):
    with pytest.raises(ValueError, match="anno mask"):
        box(project, ["pothole"])

    # Following the instruction (creating masks) lets box succeed.
    project.masks.mkdir(parents=True, exist_ok=True)
    claim_classes(project, ["pothole"])
    (project.masks / "a.txt").write_text("0 0.1 0.2 0.3 0.2 0.3 0.6\n", encoding="utf-8")
    assert box(project, ["pothole"]) == 0
    assert (project.labels / "a.txt").exists()


def test_box_malformed_mask_fails_only_that_image(project, capsys):
    project.masks.mkdir(parents=True, exist_ok=True)
    claim_classes(project, ["pothole"])
    (project.masks / "a.txt").write_text("0 0.1 0.2 0.3 0.2 0.3 0.6\n", encoding="utf-8")
    (project.masks / "bad.txt").write_text("0 0.1 0.2 0.3 0.2\n", encoding="utf-8")
    (project.masks / "c.txt").write_text("0 0.2 0.2 0.4 0.2 0.4 0.4\n", encoding="utf-8")

    assert box(project, ["pothole"]) == 1
    assert (project.labels / "a.txt").exists()
    assert not (project.labels / "bad.txt").exists()
    assert (project.labels / "c.txt").exists()
    err = capsys.readouterr().err
    assert "bad.txt:1:" in err and "3" in err


def test_box_refuses_class_guard_mismatch(project):
    claim_classes(project, ["pothole"])
    (project.masks / "a.txt").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="classes.json"):
        box(project, ["manhole"])
    assert not (project.labels / "a.txt").exists()


def test_box_refuses_txt_without_classes_json_and_recovery_works(project, tmp_path):
    import shutil

    (project.masks / "a.txt").parent.mkdir(parents=True, exist_ok=True)
    (project.masks / "a.txt").write_text("0 0.1 0.2 0.3 0.2 0.3 0.6\n", encoding="utf-8")
    with pytest.raises(ValueError, match="classes.json") as exc:
        box(project, ["pothole"])
    msg = str(exc.value)
    assert "datasets/masks" in msg and "stop any anno mask" in msg
    assert not project.classes_json.exists()

    # Follow recovery: move masks and labels away, claim classes, add mask, run box.
    backup = tmp_path / "old"
    backup.mkdir()
    shutil.move(str(project.masks), str(backup / "masks"))
    shutil.move(str(project.labels), str(backup / "labels"))
    claim_classes(project, ["pothole"])
    (project.masks / "a.txt").write_text("0 0.1 0.2 0.3 0.2 0.3 0.6\n", encoding="utf-8")
    assert box(project, ["pothole"]) == 0
    assert (project.labels / "a.txt").exists()


def test_box_force_keeps_old_label_on_zero_width_or_height_polygon(project, capsys):
    claim_classes(project, ["pothole"])
    (project.masks / "bad.txt").write_text("0 0.2 0.1 0.2 0.5 0.2 0.8\n", encoding="utf-8")
    (project.masks / "ok.txt").write_text("0 0.1 0.2 0.3 0.2 0.3 0.6\n", encoding="utf-8")
    (project.labels / "bad.txt").write_text("old-bad\n", encoding="utf-8")
    (project.labels / "ok.txt").write_text("old-ok\n", encoding="utf-8")

    assert box(project, ["pothole"], force=True) == 1
    assert (project.labels / "bad.txt").read_text(encoding="utf-8") == "old-bad\n"
    assert (project.labels / "ok.txt").read_text(encoding="utf-8") == "0 0.200000 0.400000 0.200000 0.400000\n"
    err = capsys.readouterr().err
    assert "bad.txt:1:" in err and "width or height" in err


@pytest.mark.parametrize("force", [False, True])
def test_box_directory_at_label_path_fails_only_that_image(project, capsys, force):
    claim_classes(project, ["pothole"])
    (project.masks / "a.txt").write_text("0 0.1 0.2 0.3 0.2 0.3 0.6\n", encoding="utf-8")
    (project.masks / "b.txt").write_text("0 0.1 0.2 0.3 0.2 0.3 0.6\n", encoding="utf-8")
    (project.masks / "c.txt").write_text("0 0.1 0.2 0.3 0.2 0.3 0.6\n", encoding="utf-8")
    (project.labels / "b.txt").mkdir(parents=True)

    assert box(project, ["pothole"], force=force) == 1
    assert (project.labels / "a.txt").is_file()
    assert (project.labels / "b.txt").is_dir()
    assert (project.labels / "c.txt").is_file()
    captured = capsys.readouterr()
    assert "b.txt" in captured.err
    assert "Failed masks: 1" in captured.out and "b.txt" in captured.out
