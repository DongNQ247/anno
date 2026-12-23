import os
from pathlib import Path

import pytest
import yaml

from sam3_find.project import checkpoint_path, claim_classes, parse_objects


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


def test_claim_classes_writes_data_yaml_when_missing(project):
    claim_classes(project, ["pothole", "nắp cống"])
    assert yaml.safe_load(project.data_yaml.read_text(encoding="utf-8")) == {"names": {0: "pothole", 1: "nắp cống"}}


def test_claim_classes_allows_class_named_other(project):
    claim_classes(project, ["other"])
    assert yaml.safe_load(project.data_yaml.read_text(encoding="utf-8")) == {"names": {0: "other"}}


@pytest.mark.parametrize(
    "content",
    [
        "train: images\nval: images\nnames: [pothole, manhole cover]\n# keep comment\n",
        "path: .\nnames:\n  0: pothole\n  1: manhole cover\n",
        "base: &base [pothole, manhole cover]\nnames: *base\n",
        '"<<": defaults\nnames: [pothole, manhole cover]\n',
    ],
)
def test_claim_classes_accepts_list_or_mapping_without_rewriting(project, content):
    project.data_yaml.write_text(content, encoding="utf-8")
    before = project.data_yaml.read_bytes()
    claim_classes(project, ["pothole", "manhole cover"])
    assert project.data_yaml.read_bytes() == before


@pytest.mark.parametrize(
    "content, objects",
    [
        ("names: [pothole, manhole]\n", ["manhole", "pothole"]),
        ("names: {0: pothole, 1: manhole, 2: drain}\n", ["pothole", "manhole"]),
        ("names: {0: pothole}\n", ["pothole", "manhole"]),
        ("names: {0: pothole, 2: manhole}\n", ["pothole", "manhole"]),
        ("train: images\n", ["pothole"]),
        ("names: [\n", ["pothole"]),
        ("[]\n", ["pothole"]),
        ("names: pothole\n", ["pothole"]),
        ("names: {0: pothole, false: pothole}\n", ["pothole"]),
        ("names: {0: pothole, 0: manhole}\n", ["manhole"]),
        ("names: {0: pothole, 0.0: manhole}\n", ["pothole"]),
        ("names: {0: pothole, 1: drain, true: manhole}\n", ["pothole", "manhole"]),
        ("names: {[0]: pothole}\n", ["pothole"]),
        ("names: [drain]\nnames: [pothole]\n", ["pothole"]),
        ("names: [pothole]\nnames: [drain]\n", ["drain"]),
        ("train: a\ntrain: b\nnames: [pothole]\n", ["pothole"]),
        ('names: {0: ""}\n', ["pothole"]),
        ("names: {0: 5}\n", ["pothole"]),
        ("base: &b {0: pothole, 0: manhole}\nnames: *b\n", ["manhole"]),
        ("&r\n<<: *r\n", ["pothole"]),
    ],
)
def test_claim_classes_rejects_mismatched_or_bad_data_yaml_without_rewriting(project, content, objects):
    project.data_yaml.write_text(content, encoding="utf-8")
    before = project.data_yaml.read_bytes()
    with pytest.raises(ValueError, match="data.yaml") as exc:
        claim_classes(project, objects)
    assert "\n" not in str(exc.value)
    assert project.data_yaml.read_bytes() == before


@pytest.mark.parametrize(
    "content, objects",
    [
        ("names: {0: pothole, 0: manhole}\n", ["manhole"]),
        ("base: &b {0: pothole, 0: manhole}\nnames: *b\n", ["manhole"]),
    ],
)
def test_claim_classes_reports_duplicate_integer_id_reason(project, content, objects):
    project.data_yaml.write_text(content, encoding="utf-8")
    before = project.data_yaml.read_bytes()
    with pytest.raises(ValueError, match="duplicate key") as exc:
        claim_classes(project, objects)
    assert "data.yaml" in str(exc.value)
    assert project.data_yaml.read_bytes() == before


def test_claim_classes_error_shows_both_orders(project):
    project.data_yaml.write_text("names: [pothole, manhole]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="data.yaml") as exc:
        claim_classes(project, ["manhole", "pothole"])
    msg = str(exc.value)
    assert "pothole" in msg and "manhole" in msg
    assert "sam3-find pothole manhole" in msg


def test_claim_classes_rejects_bad_encoding_without_rewriting(project):
    data = "names: [pothole]\n".encode("utf-16")
    project.data_yaml.write_bytes(data)
    with pytest.raises(ValueError, match="data.yaml") as exc:
        claim_classes(project, ["pothole"])
    assert "\n" not in str(exc.value)
    assert project.data_yaml.read_bytes() == data


def test_claim_classes_refuses_missing_data_yaml_when_labels_exist(project):
    (project.labels / "a.txt").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="data.yaml"):
        claim_classes(project, ["pothole"])
    assert not project.data_yaml.exists()


@pytest.mark.skipif(os.geteuid() == 0, reason="root bypasses directory mode 0300")
def test_claim_classes_refuses_unlistable_labels_dir(project):
    (project.labels / "a.txt").write_text("1 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    project.labels.chmod(0o300)
    try:
        with pytest.raises(PermissionError):
            claim_classes(project, ["pothole"])
        assert not project.data_yaml.exists()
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
