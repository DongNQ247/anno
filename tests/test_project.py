import json
import os
import shutil
from pathlib import Path

import pytest
import yaml

from anno.project import (
    Project,
    check_classes,
    checkpoint_path,
    claim_classes,
    init,
    parse_objects,
    read_objects,
)


def test_project_paths(tmp_path):
    p = Project(tmp_path)
    assert p.images == tmp_path / "datasets/images"
    assert p.masks == tmp_path / "datasets/masks"
    assert p.labels == tmp_path / "datasets/labels"
    assert p.data_yaml == tmp_path / "datasets/data.yaml"
    assert p.classes_json == tmp_path / "datasets/masks/classes.json"
    assert p.cache == tmp_path / "work/cache"
    assert p.preview == tmp_path / "work/preview"
    assert p.visual == tmp_path / "work/visual"
    assert p.zip_path == tmp_path / "dataset.zip"


def test_init_creates_folders_and_sample_data_yaml_and_never_overwrites(tmp_path):
    p = Project(tmp_path)
    created, kept = init(p)
    assert created == ["datasets/images", "datasets/masks", "datasets/labels", "datasets/data.yaml"]
    assert kept == []
    assert p.images.is_dir() and p.masks.is_dir() and p.labels.is_dir()
    text = p.data_yaml.read_text(encoding="utf-8")
    assert yaml.safe_load(text) == {"names": {}}
    assert "#" in text and "pothole" in text

    p.data_yaml.write_text("names:\n  0: pothole\n", encoding="utf-8")
    created2, kept2 = init(p)
    assert created2 == []
    assert kept2 == ["datasets/images", "datasets/masks", "datasets/labels", "datasets/data.yaml"]
    assert p.data_yaml.read_text(encoding="utf-8") == "names:\n  0: pothole\n"


def test_parse_objects_strips_outer_spaces():
    assert parse_objects([" pothole ", "manhole cover"]) == ["pothole", "manhole cover"]


@pytest.mark.parametrize(
    "values",
    [
        [],
        [""],
        ["  "],
        ["pothole", "Pothole"],
        [" pothole ", "POTHOLE"],
        ["nắp cống", "NẮP CỐNG"],
    ],
)
def test_parse_objects_rejects_empty_and_case_insensitive_duplicates(values):
    with pytest.raises(ValueError):
        parse_objects(values)


@pytest.mark.parametrize(
    "content, expected",
    [
        ("train: images\nval: images\nnames: [pothole, manhole cover]\n# keep comment\n", ["pothole", "manhole cover"]),
        ("path: .\nnames:\n  0: pothole\n  1: manhole cover\n", ["pothole", "manhole cover"]),
        ("names:\n  1: manhole cover\n  0: pothole\n", ["pothole", "manhole cover"]),
        ("names: [' pothole ', 'nắp cống']\n", ["pothole", "nắp cống"]),
        ("base: &base [pothole, manhole cover]\nnames: *base\n", ["pothole", "manhole cover"]),
        ('"<<" : defaults\nnames: [pothole, manhole cover]\n', ["pothole", "manhole cover"]),
    ],
)
def test_read_objects_accepts_list_or_mapping_without_rewriting(project, content, expected):
    project.data_yaml.write_text(content, encoding="utf-8")
    before = project.data_yaml.read_bytes()
    assert read_objects(project) == expected
    assert project.data_yaml.read_bytes() == before


def test_read_objects_rejects_missing_or_empty_with_example(project):
    with pytest.raises(ValueError, match="datasets/data.yaml") as exc:
        read_objects(project)
    assert "anno init" in str(exc.value)

    init(project)
    with pytest.raises(ValueError, match="datasets/data.yaml") as exc:
        read_objects(project)
    msg = str(exc.value)
    assert "pothole" in msg and "names" in msg


@pytest.mark.parametrize(
    "content, reason",
    [
        ("names: {1: pothole, 2: manhole}\n", "0..1"),
        ("names: {0: pothole, 2: manhole}\n", "0..1"),
        ("names: []\n", "names"),
        ("train: images\n", "names"),
        ("names: [\n", "cannot read"),
        ("[]\n", "names"),
        ("names: pothole\n", "mapping or list"),
        ("names: [pothole, Pothole]\n", "duplicate"),
        ("names: [nắp cống, NẮP CỐNG]\n", "duplicate"),
        ('names: {0: ""}\n', "non-empty"),
        ('names: {0: "  "}\n', "non-empty"),
        ("names: {0: 5}\n", "non-empty"),
        ("names: {0: pothole, false: pothole}\n", "duplicate key"),
        ("names: {0: pothole, 0: manhole}\n", "duplicate key"),
        ("names: {0: pothole, 0.0: manhole}\n", "duplicate key"),
        ("names: {0: pothole, 1: drain, true: manhole}\n", "duplicate key"),
        ("names: {[0]: pothole}\n", "unhashable"),
        ("names: [drain]\nnames: [pothole]\n", "duplicate key"),
        ("train: a\ntrain: b\nnames: [pothole]\n", "duplicate key"),
        ("base: &b {0: pothole, 0: manhole}\nnames: *b\n", "duplicate key"),
        ("<<: {names: [drain]}\n", "write the values out"),
        ("names: {<<: {0: drain}}\n", "write the values out"),
        ("&r\n<<: *r\n", "write the values out"),
    ],
)
def test_read_objects_rejects_bad_data_yaml_with_reason(project, content, reason):
    project.data_yaml.write_text(content, encoding="utf-8")
    before = project.data_yaml.read_bytes()
    with pytest.raises(ValueError, match="datasets/data.yaml") as exc:
        read_objects(project)
    msg = str(exc.value)
    assert "\n" not in msg
    assert reason in msg
    assert project.data_yaml.read_bytes() == before


def test_read_objects_rejects_bad_encoding_without_rewriting(project):
    data = "names: [pothole]\n".encode("utf-16")
    project.data_yaml.write_bytes(data)
    with pytest.raises(ValueError, match="datasets/data.yaml") as exc:
        read_objects(project)
    assert "\n" not in str(exc.value)
    assert project.data_yaml.read_bytes() == data


def test_claim_classes_writes_classes_json_and_check_classes_does_not(project):
    check_classes(project, ["pothole", "nắp cống"])
    assert not project.classes_json.exists()

    claim_classes(project, ["pothole", "nắp cống"])
    assert json.loads(project.classes_json.read_text(encoding="utf-8")) == ["pothole", "nắp cống"]

    before = project.classes_json.read_bytes()
    claim_classes(project, ["pothole", "nắp cống"])
    check_classes(project, ["pothole", "nắp cống"])
    assert project.classes_json.read_bytes() == before


@pytest.mark.parametrize(
    "stored, current",
    [
        (["pothole", "manhole"], ["pothole", "drain"]),  # renamed
        (["pothole", "manhole"], ["manhole", "pothole"]),  # reordered
        (["pothole"], ["pothole", "manhole"]),  # added
        (["pothole", "manhole"], ["pothole"]),  # removed
    ],
)
@pytest.mark.parametrize("guard", [claim_classes, check_classes])
def test_class_guard_refuses_changes_and_shows_both_lists_and_recovery(project, stored, current, guard):
    claim_classes(project, stored)
    with pytest.raises(ValueError) as exc:
        guard(project, current)
    msg = str(exc.value)
    assert "classes.json" in msg and "data.yaml" in msg
    for name in (*stored, *current):
        assert name in msg
    assert "restore datasets/data.yaml" in msg
    assert "stop any anno mask that is still running" in msg
    assert "move datasets/masks and datasets/labels away and run anno mask again" in msg


def test_class_guard_recovery_instructions_work(project, tmp_path):
    project.masks.mkdir(parents=True, exist_ok=True)
    claim_classes(project, ["pothole", "manhole"])
    (project.masks / "a.txt").write_text("", encoding="utf-8")
    (project.labels / "a.txt").write_text("", encoding="utf-8")

    # Changed data.yaml fails.
    with pytest.raises(ValueError, match="move datasets/masks and datasets/labels away"):
        claim_classes(project, ["manhole", "pothole"])

    # Option 1: restore data.yaml (original list).
    claim_classes(project, ["pothole", "manhole"])

    # Option 2: move datasets/masks and datasets/labels away, then run claim_classes again.
    backup = tmp_path / "backup"
    backup.mkdir()
    shutil.move(str(project.masks), str(backup / "masks"))
    shutil.move(str(project.labels), str(backup / "labels"))
    claim_classes(project, ["manhole", "pothole"])
    assert json.loads(project.classes_json.read_text(encoding="utf-8")) == ["manhole", "pothole"]


@pytest.mark.parametrize("has_masks, has_labels", [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize("guard", [claim_classes, check_classes])
def test_class_guard_refuses_txt_without_classes_json(project, has_masks, has_labels, guard):
    project.masks.mkdir(parents=True, exist_ok=True)
    if has_masks:
        (project.masks / "a.txt").write_text("", encoding="utf-8")
    if has_labels:
        (project.labels / "a.txt").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="classes.json") as exc:
        guard(project, ["pothole"])
    msg = str(exc.value)
    if has_masks:
        assert "datasets/masks" in msg
    if has_labels:
        assert "datasets/labels" in msg
    assert "stop any anno mask that is still running" in msg
    assert "move datasets/masks and datasets/labels away and run anno mask again" in msg
    assert not project.classes_json.exists()


@pytest.mark.parametrize("content", ["{bad json", '{"a": 1}', "[1, 2]"])
def test_class_guard_rejects_corrupt_classes_json(project, content):
    project.masks.mkdir(parents=True, exist_ok=True)
    project.classes_json.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match="datasets/masks/classes.json"):
        check_classes(project, ["pothole"])
    with pytest.raises(ValueError, match="datasets/masks/classes.json"):
        claim_classes(project, ["pothole"])


@pytest.mark.skipif(os.geteuid() == 0, reason="root bypasses directory mode 0300")
def test_claim_classes_refuses_unlistable_labels_dir(project):
    (project.labels / "a.txt").write_text("1 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    project.labels.chmod(0o300)
    try:
        with pytest.raises(PermissionError):
            claim_classes(project, ["pothole"])
        assert not project.classes_json.exists()
    finally:
        project.labels.chmod(0o755)


def test_checkpoint_path_prefers_flag_and_expands_tilde(monkeypatch):
    monkeypatch.setenv("SAM3_CHECKPOINT", "~/env.pt")
    assert checkpoint_path("~/flag.pt") == Path("~/flag.pt").expanduser()
    assert checkpoint_path(None) == Path("~/env.pt").expanduser()


def test_checkpoint_path_error_names_both_sources(monkeypatch):
    monkeypatch.delenv("SAM3_CHECKPOINT", raising=False)
    with pytest.raises(ValueError) as exc:
        checkpoint_path(None)
    msg = str(exc.value)
    assert "--checkpoint" in msg and "SAM3_CHECKPOINT" in msg

    monkeypatch.setenv("SAM3_CHECKPOINT", "")
    with pytest.raises(ValueError) as exc:
        checkpoint_path(None)
    msg = str(exc.value)
    assert "--checkpoint" in msg and "SAM3_CHECKPOINT" in msg
