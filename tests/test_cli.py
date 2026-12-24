import re
import shlex

import pytest
from conftest import FakeSam, square_image

from sam3_find import check, cli


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv("SAM3_CHECKPOINT", raising=False)


def finds_square(image, phrase):
    box = image.getbbox()
    return [(0.9, box)] if phrase == "pothole" and box else []


@pytest.mark.parametrize(
    "argv, expected",
    [
        (["run", "pothole"], "sam3-find pothole"),
        ([" run ", "pothole"], "sam3-find pothole"),
        (["preview", "2"], "--preview"),
        (["doctor"], "--check"),
        (["init"], "init"),
        (["compile"], "compile"),
    ],
)
def test_old_subcommands_exit_2_with_right_command(argv, expected, project, monkeypatch, capsys):
    monkeypatch.chdir(project.root)
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == 2
    assert expected in capsys.readouterr().err
    assert not project.data_yaml.exists() and not list(project.labels.glob("*.txt"))


def test_no_object_without_check_exits_2(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main([])
    assert exc.value.code == 2
    assert "OBJECT" in capsys.readouterr().err


def test_check_rejects_objects_and_preview():
    for argv in (["--check", "pothole"], ["--check", "--preview", "2"]):
        with pytest.raises(SystemExit) as exc:
            cli.main(argv)
        assert exc.value.code == 2


@pytest.mark.parametrize(
    "argv",
    [
        ["pothole", "--preview", "0"],
        ["pothole", "--preview", "-1"],
        ["pothole", "--threshold", "0.05"],
        ["pothole", "--threshold", "1.1"],
        ["pothole", "--threshold", "x"],
        ["pothole", "--threshold", "nan"],
    ],
)
def test_invalid_option_values_exit_2(argv):
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == 2


def test_default_threshold_keeps_only_the_higher_scoring_box(project, monkeypatch, capsys, tmp_path):
    square_image(project.images / "a.png")
    ckpt = tmp_path / "sam3.pt"
    ckpt.write_bytes(b"x")

    def two_boxes(image, phrase):
        if image.size != (1000, 500) or phrase != "pothole":
            return []
        return [(0.45, (100, 100, 200, 200)), (0.55, (500, 200, 600, 300))]

    monkeypatch.chdir(project.root)
    monkeypatch.setattr("sam3_find.detect.Sam3", lambda checkpoint: FakeSam(two_boxes))
    assert cli.main(["pothole", "--checkpoint", str(ckpt)]) == 0
    assert (project.labels / "a.txt").read_text(encoding="utf-8") == "0 0.550000 0.500000 0.100000 0.200000\n"
    assert "Threshold: 0.50 (change with --threshold)" in capsys.readouterr().out


def test_missing_images_and_checkpoint_give_one_error_line_and_exit_1(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert cli.main(["pothole"]) == 1
    lines = capsys.readouterr().err.strip().splitlines()
    assert len(lines) == 1 and lines[0].startswith("error: ") and "datasets/images" in lines[0]

    (tmp_path / "datasets/images").mkdir(parents=True)
    assert cli.main(["pothole"]) == 1
    lines = capsys.readouterr().err.strip().splitlines()
    assert len(lines) == 1 and lines[0].startswith("error: ")
    assert "--checkpoint" in lines[0] and "SAM3_CHECKPOINT" in lines[0]
    assert not (tmp_path / "datasets/data.yaml").exists()


@pytest.mark.parametrize(
    "objects",
    [
        [""],
        ["  "],
        ["pothole", "  "],
        ["pothole", "Pothole"],
        [" pothole ", "POTHOLE"],
    ],
)
def test_objects_validated_before_sam3_loads(project, monkeypatch, capsys, tmp_path, objects):
    square_image(project.images / "a.png")
    ckpt = tmp_path / "sam3.pt"
    ckpt.write_bytes(b"x")
    sam = FakeSam(finds_square)
    monkeypatch.chdir(project.root)
    monkeypatch.setattr("sam3_find.detect.Sam3", lambda checkpoint: sam)
    with pytest.raises(SystemExit) as exc:
        cli.main([*objects, "--checkpoint", str(ckpt)])
    assert exc.value.code == 2
    assert sam.loads == 0
    assert not project.data_yaml.exists() and not list(project.labels.glob("*.txt"))


@pytest.mark.parametrize(
    "error, expected",
    [
        (
            ImportError("No module named 'sam3'\ninstall dependencies"),
            "error: No module named 'sam3' install dependencies",
        ),
        (
            RuntimeError("CUDA out of memory\nline 2\n  line 3"),
            "error: CUDA out of memory line 2 line 3",
        ),
    ],
)
def test_model_load_error_stops_with_one_line(project, monkeypatch, capsys, tmp_path, error, expected):
    square_image(project.images / "a.png")
    ckpt = tmp_path / "sam3.pt"
    ckpt.write_bytes(b"x")

    class BrokenSam(FakeSam):
        def load(self):
            raise error

    monkeypatch.chdir(project.root)
    monkeypatch.setattr("sam3_find.detect.Sam3", lambda checkpoint: BrokenSam())
    assert cli.main(["pothole", "--checkpoint", str(ckpt)]) == 1
    lines = capsys.readouterr().err.strip().splitlines()
    assert lines == [expected]
    assert not list(project.labels.glob("*.txt"))


def test_ctrl_c_exits_130(project, monkeypatch, tmp_path):
    square_image(project.images / "a.png")
    ckpt = tmp_path / "sam3.pt"
    ckpt.write_bytes(b"x")

    class InterruptSam(FakeSam):
        def load(self):
            raise KeyboardInterrupt()

    monkeypatch.chdir(project.root)
    monkeypatch.setattr("sam3_find.detect.Sam3", lambda checkpoint: InterruptSam())
    assert cli.main(["pothole", "--checkpoint", str(ckpt)]) == 130


def test_check_command_output_and_exit_code(project, monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(project.root)
    monkeypatch.setattr(check, "_default_cuda", lambda: (True, 8))
    assert cli.main(["--check"]) == 1
    out = capsys.readouterr().out
    assert "[ok] gpu:" in out and "[fail] checkpoint:" in out and "[warn] images:" in out

    ckpt = tmp_path / "sam3.pt"
    ckpt.write_bytes(b"x")
    square_image(project.images / "a.png")
    assert cli.main(["--check", "--checkpoint", str(ckpt)]) == 0
    out = capsys.readouterr().out
    assert "[ok] gpu:" in out and "[ok] checkpoint:" in out and "[ok] images:" in out


@pytest.mark.parametrize(
    "stored, given",
    [
        ("manhole cover", "manhole cover"),
        ("manhole  cover", "manhole cover"),
    ],
)
def test_recovery_other_order(project, monkeypatch, capsys, tmp_path, stored, given):
    square_image(project.images / "a.png")
    project.data_yaml.write_text(f"names: [pothole, '{stored}']\n", encoding="utf-8")
    ckpt = tmp_path / "sam3.pt"
    ckpt.write_bytes(b"x")
    monkeypatch.chdir(project.root)
    monkeypatch.setattr("sam3_find.detect.Sam3", lambda checkpoint: FakeSam(finds_square))

    assert cli.main([given, "pothole", "--checkpoint", str(ckpt)]) == 1
    err = capsys.readouterr().err
    assert stored in err and given in err
    match = re.search(r"run (sam3-find .+?) or use a new project folder", err)
    assert match is not None, f"no recovery command in: {err}"
    argv = shlex.split(match.group(1))[1:]
    assert cli.main([*argv, "--checkpoint", str(ckpt)]) == 0
    assert (project.labels / "a.txt").exists()


def test_recovery_missing_checkpoint(project, monkeypatch, capsys, tmp_path):
    square_image(project.images / "a.png")
    ckpt = tmp_path / "sam3.pt"
    ckpt.write_bytes(b"x")
    monkeypatch.chdir(project.root)
    monkeypatch.setattr("sam3_find.detect.Sam3", lambda checkpoint: FakeSam(finds_square))

    assert cli.main(["pothole"]) == 1
    err = capsys.readouterr().err
    assert "set SAM3_CHECKPOINT" in err
    monkeypatch.setenv("SAM3_CHECKPOINT", str(ckpt))
    assert cli.main(["pothole"]) == 0
    assert (project.labels / "a.txt").exists()


@pytest.mark.parametrize(
    "content, objects",
    [
        ("<<: {names: [drain], names: [pothole]}\n", ["pothole"]),
        ("names: {<<: {0: drain}, <<: {0: pothole}}\n", ["pothole"]),
        ("names: {<<: {0: drain}, <<: {0: pothole}}\n", ["drain"]),
        ("base: &b {names: [drain]}\nmid: &m {<<: *b, names: [pothole]}\n<<: *m\n", ["pothole"]),
        ("names: {<<: {0: drain}, false: pothole}\n", ["pothole"]),
        ("names: {<<: {0: drain}, 0.0: pothole}\n", ["pothole"]),
    ],
)
def test_cli_rejects_yaml_merge_keys_without_writing(project, monkeypatch, capsys, tmp_path, content, objects):
    square_image(project.images / "a.png")
    project.data_yaml.write_text(content, encoding="utf-8")
    before = project.data_yaml.read_bytes()
    ckpt = tmp_path / "sam3.pt"
    ckpt.write_bytes(b"x")
    sam = FakeSam(finds_square)
    monkeypatch.chdir(project.root)
    monkeypatch.setattr("sam3_find.detect.Sam3", lambda checkpoint: sam)

    assert cli.main([*objects, "--checkpoint", str(ckpt)]) == 1
    lines = capsys.readouterr().err.strip().splitlines()
    assert len(lines) == 1
    assert "datasets/data.yaml" in lines[0] and "<<" in lines[0] and "write the values out" in lines[0]
    assert sam.loads == 0
    assert not list(project.labels.glob("*.txt"))
    assert project.data_yaml.read_bytes() == before
