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
        (["preview", "2"], "--preview"),
        (["doctor"], "--check"),
        (["init"], "init"),
        (["compile"], "compile"),
    ],
)
def test_old_subcommands_exit_2_with_right_command(argv, expected, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == 2
    assert expected in capsys.readouterr().err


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


def test_objects_validated_before_sam3_loads(project, monkeypatch, capsys, tmp_path):
    square_image(project.images / "a.png")
    ckpt = tmp_path / "sam3.pt"
    ckpt.write_bytes(b"x")
    sam = FakeSam(finds_square)
    monkeypatch.chdir(project.root)
    monkeypatch.setattr("sam3_find.detect.Sam3", lambda checkpoint: sam)
    assert cli.main(["pothole", "Pothole", "--checkpoint", str(ckpt)]) == 1
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and err[0].startswith("error: ")
    assert sam.loads == 0


def test_model_load_error_stops_with_one_line(project, monkeypatch, capsys, tmp_path):
    square_image(project.images / "a.png")
    ckpt = tmp_path / "sam3.pt"
    ckpt.write_bytes(b"x")

    class BrokenSam(FakeSam):
        def load(self):
            raise RuntimeError("CUDA out of memory")

    monkeypatch.chdir(project.root)
    monkeypatch.setattr("sam3_find.detect.Sam3", lambda checkpoint: BrokenSam())
    assert cli.main(["pothole", "--checkpoint", str(ckpt)]) == 1
    lines = capsys.readouterr().err.strip().splitlines()
    assert len(lines) == 1 and lines[0] == "error: CUDA out of memory"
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


def test_recovery_other_order(project, monkeypatch, capsys, tmp_path):
    square_image(project.images / "a.png")
    project.data_yaml.write_text("names: [pothole, manhole cover]\n", encoding="utf-8")
    ckpt = tmp_path / "sam3.pt"
    ckpt.write_bytes(b"x")
    monkeypatch.chdir(project.root)
    monkeypatch.setattr("sam3_find.detect.Sam3", lambda checkpoint: FakeSam(finds_square))

    assert cli.main(["manhole cover", "pothole", "--checkpoint", str(ckpt)]) == 1
    err = capsys.readouterr().err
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
