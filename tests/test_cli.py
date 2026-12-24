import shutil

import pytest
import torch
from conftest import FakeSam, rect_poly, square_image

from anno import __version__, check, cli
from anno.geometry import Det
from anno.project import Project


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv("SAM3_CHECKPOINT", raising=False)


def finds_square(image, phrase):
    box = image.getbbox()
    return [Det(0.9, box, rect_poly(box))] if phrase == "pothole" and box else []


def test_help_variants_print_same_guide_in_spec_order(capsys):
    outputs = []
    for argv in ([], ["help"], ["-h"], ["--help"]):
        assert cli.main(argv) == 0
        outputs.append(capsys.readouterr().out)
    assert outputs[0] == outputs[1] == outputs[2] == outputs[3]
    guide = outputs[0]
    order = ["help", "init", "doctor", "preview", "mask", "box", "visual", "zip"]
    positions = [guide.index(f"  anno {cmd}") for cmd in order]
    assert positions == sorted(positions)
    assert "--threshold" in guide and "--checkpoint" in guide
    assert "--force" in guide and "--mask" in guide
    assert "--version" in guide


def test_version_prints_package_version_and_exits_0(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exc:
        cli.main(["--version"])
    assert exc.value.code == 0
    captured = capsys.readouterr()
    assert captured.out == f"anno {__version__}\n"
    assert captured.err == ""


@pytest.mark.parametrize("arg", ["--vers", "-v", "version"])
def test_unrecognized_version_forms_exit_2(arg, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main([arg])
    assert exc.value.code == 2
    assert arg in capsys.readouterr().err


def test_unknown_command_exits_2(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["bogus"])
    assert exc.value.code == 2
    assert "bogus" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv",
    [
        ["preview", "0"],
        ["preview", "-1"],
        ["preview", "--threshold", "0.05"],
        ["mask", "--threshold", "0.05"],
        ["mask", "--threshold", "1.1"],
        ["mask", "--threshold", "x"],
        ["mask", "--threshold", "nan"],
        ["mask", "--preview", "2"],
    ],
)
def test_invalid_option_values_exit_2(argv):
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == 2


def test_init_then_doctor_and_mask_fail_with_example(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(check, "_default_cuda", lambda: (True, 8))
    assert cli.main(["init"]) == 0
    out = capsys.readouterr().out
    assert "datasets/images" in out and "datasets/data.yaml" in out

    # Second run changes nothing.
    (tmp_path / "datasets/data.yaml").write_text("names: {}\n# custom\n", encoding="utf-8")
    assert cli.main(["init"]) == 0
    assert (tmp_path / "datasets/data.yaml").read_text(encoding="utf-8") == "names: {}\n# custom\n"

    assert cli.main(["doctor"]) == 1
    out = capsys.readouterr().out
    assert "[fail] data.yaml:" in out and "datasets/data.yaml" in out and "pothole" in out

    assert cli.main(["mask"]) == 1
    err = capsys.readouterr().err
    assert "datasets/data.yaml" in err and "pothole" in err


def test_default_threshold_keeps_only_the_higher_scoring_box(project, monkeypatch, capsys, tmp_path):
    project.data_yaml.write_text("names: [pothole]\n", encoding="utf-8")
    square_image(project.images / "a.png")
    ckpt = tmp_path / "sam3.pt"
    ckpt.write_bytes(b"x")

    def two_boxes(image, phrase):
        if image.size != (1000, 500) or phrase != "pothole":
            return []
        return [
            Det(0.45, (100, 100, 200, 200), rect_poly((100, 100, 200, 200))),
            Det(0.55, (500, 200, 600, 300), rect_poly((500, 200, 600, 300))),
        ]

    monkeypatch.chdir(project.root)
    monkeypatch.setattr("anno.detect.Sam3", lambda checkpoint: FakeSam(two_boxes))
    assert cli.main(["mask", "--checkpoint", str(ckpt)]) == 0
    assert (project.masks / "a.txt").read_text(encoding="utf-8") == (
        "0 0.500000 0.400000 0.600000 0.400000 0.600000 0.600000 0.500000 0.600000\n"
    )
    assert "Threshold: 0.50 (change with --threshold)" in capsys.readouterr().out


def test_missing_images_and_checkpoint_give_one_error_line_and_exit_1(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "datasets").mkdir()
    (tmp_path / "datasets/data.yaml").write_text("names: [pothole]\n", encoding="utf-8")
    assert cli.main(["mask"]) == 1
    lines = capsys.readouterr().err.strip().splitlines()
    assert len(lines) == 1 and lines[0].startswith("error: ") and "datasets/images" in lines[0]

    (tmp_path / "datasets/images").mkdir(parents=True)
    assert cli.main(["mask"]) == 1
    lines = capsys.readouterr().err.strip().splitlines()
    assert len(lines) == 1 and lines[0].startswith("error: ")
    assert "--checkpoint" in lines[0] and "SAM3_CHECKPOINT" in lines[0]
    assert not (tmp_path / "datasets/masks/classes.json").exists()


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
    project.data_yaml.write_text("names: [pothole]\n", encoding="utf-8")
    square_image(project.images / "a.png")
    ckpt = tmp_path / "sam3.pt"
    ckpt.write_bytes(b"x")

    class BrokenSam(FakeSam):
        def load(self):
            raise error

    monkeypatch.chdir(project.root)
    monkeypatch.setattr("anno.detect.Sam3", lambda checkpoint: BrokenSam())
    assert cli.main(["mask", "--checkpoint", str(ckpt)]) == 1
    lines = capsys.readouterr().err.strip().splitlines()
    assert lines == [expected]
    assert not list(project.labels.glob("*.txt"))


def test_ctrl_c_exits_130(project, monkeypatch, tmp_path):
    project.data_yaml.write_text("names: [pothole]\n", encoding="utf-8")
    square_image(project.images / "a.png")
    ckpt = tmp_path / "sam3.pt"
    ckpt.write_bytes(b"x")

    class InterruptSam(FakeSam):
        def load(self):
            raise KeyboardInterrupt()

    monkeypatch.chdir(project.root)
    monkeypatch.setattr("anno.detect.Sam3", lambda checkpoint: InterruptSam())
    assert cli.main(["mask", "--checkpoint", str(ckpt)]) == 130


def test_doctor_command_output_and_exit_code(project, monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(project.root)
    monkeypatch.setattr(check, "_default_cuda", lambda: (True, 8))
    assert cli.main(["doctor"]) == 1
    out = capsys.readouterr().out
    assert "[ok] gpu:" in out and "[fail] checkpoint:" in out and "[fail] data.yaml:" in out and "[warn] images:" in out

    ckpt = tmp_path / "sam3.pt"
    ckpt.write_bytes(b"x")
    project.data_yaml.write_text("names: [pothole]\n", encoding="utf-8")
    square_image(project.images / "a.png")
    assert cli.main(["doctor", "--checkpoint", str(ckpt)]) == 0
    out = capsys.readouterr().out
    assert "[ok] gpu:" in out and "[ok] checkpoint:" in out and "[ok] data.yaml:" in out and "[ok] images:" in out


def test_mask_class_guard_recovery(project, monkeypatch, capsys, tmp_path):
    square_image(project.images / "a.png")
    project.data_yaml.write_text("names: [pothole, manhole]\n", encoding="utf-8")
    ckpt = tmp_path / "sam3.pt"
    ckpt.write_bytes(b"x")
    monkeypatch.chdir(project.root)
    monkeypatch.setattr("anno.detect.Sam3", lambda checkpoint: FakeSam(finds_square))

    assert cli.main(["mask", "--checkpoint", str(ckpt)]) == 0
    project.data_yaml.write_text("names: [manhole, pothole]\n", encoding="utf-8")

    # Fails without even passing checkpoint because check_classes runs before checkpoint_path.
    assert cli.main(["mask"]) == 1
    err = capsys.readouterr().err
    assert "pothole" in err and "manhole" in err
    assert "restore datasets/data.yaml" in err
    assert "move datasets/masks and datasets/labels away and run anno mask again" in err

    # Recovery 1: restore data.yaml.
    project.data_yaml.write_text("names: [pothole, manhole]\n", encoding="utf-8")
    assert cli.main(["mask", "--checkpoint", str(ckpt)]) == 0

    # Recovery 2: change data.yaml, move masks and labels away, run anno mask again.
    project.data_yaml.write_text("names: [manhole, pothole]\n", encoding="utf-8")
    backup = tmp_path / "backup"
    backup.mkdir()
    shutil.move(str(project.masks), str(backup / "masks"))
    shutil.move(str(project.labels), str(backup / "labels"))
    assert cli.main(["mask", "--checkpoint", str(ckpt)]) == 0


def test_recovery_missing_checkpoint(project, monkeypatch, capsys, tmp_path):
    project.data_yaml.write_text("names: [pothole]\n", encoding="utf-8")
    square_image(project.images / "a.png")
    ckpt = tmp_path / "sam3.pt"
    ckpt.write_bytes(b"x")
    monkeypatch.chdir(project.root)
    monkeypatch.setattr("anno.detect.Sam3", lambda checkpoint: FakeSam(finds_square))

    assert cli.main(["mask"]) == 1
    err = capsys.readouterr().err
    assert "set SAM3_CHECKPOINT" in err
    monkeypatch.setenv("SAM3_CHECKPOINT", str(ckpt))
    assert cli.main(["mask"]) == 0
    assert (project.masks / "a.txt").exists()


def test_preview_default_is_five_and_accepts_count(tmp_path, monkeypatch, tmp_path_factory):
    p = Project(tmp_path)
    p.images.mkdir(parents=True)
    p.data_yaml.write_text("names: [pothole]\n", encoding="utf-8")
    for i in range(6):
        square_image(p.images / f"{i}.png")
    ckpt = tmp_path_factory.mktemp("ckpt") / "sam3.pt"
    ckpt.write_bytes(b"x")
    monkeypatch.chdir(p.root)
    monkeypatch.setattr("anno.detect.Sam3", lambda checkpoint: FakeSam(finds_square))

    assert cli.main(["preview", "--checkpoint", str(ckpt)]) == 0
    assert len(list(p.preview.iterdir())) == 5
    assert not p.classes_json.exists()

    assert cli.main(["preview", "2", "--checkpoint", str(ckpt)]) == 0


@pytest.mark.parametrize(
    "content",
    [
        "<<: {names: [drain], names: [pothole]}\n",
        "names: {<<: {0: drain}, <<: {0: pothole}}\n",
        "base: &b {names: [drain]}\nmid: &m {<<: *b, names: [pothole]}\n<<: *m\n",
        "names: {<<: {0: drain}, false: pothole}\n",
        "names: {<<: {0: drain}, 0.0: pothole}\n",
    ],
)
def test_cli_rejects_yaml_merge_keys_without_writing(project, monkeypatch, capsys, tmp_path, content):
    square_image(project.images / "a.png")
    project.data_yaml.write_text(content, encoding="utf-8")
    before = project.data_yaml.read_bytes()
    ckpt = tmp_path / "sam3.pt"
    ckpt.write_bytes(b"x")
    sam = FakeSam(finds_square)
    monkeypatch.chdir(project.root)
    monkeypatch.setattr("anno.detect.Sam3", lambda checkpoint: sam)

    assert cli.main(["mask", "--checkpoint", str(ckpt)]) == 1
    lines = capsys.readouterr().err.strip().splitlines()
    assert len(lines) == 1
    assert "datasets/data.yaml" in lines[0] and "<<" in lines[0] and "write the values out" in lines[0]
    assert sam.loads == 0
    assert not list(project.labels.glob("*.txt"))
    assert project.data_yaml.read_bytes() == before


def test_cli_box_visual_zip_end_to_end_and_class_guard(project, monkeypatch, capsys):
    import zipfile

    square_image(project.images / "a.png")
    project.data_yaml.write_text("names: [pothole]\n", encoding="utf-8")
    project.masks.mkdir(parents=True, exist_ok=True)
    project.classes_json.write_text('["pothole"]\n', encoding="utf-8")
    (project.masks / "a.txt").write_text("0 0.1 0.2 0.3 0.2 0.3 0.6\n", encoding="utf-8")
    monkeypatch.chdir(project.root)

    assert cli.main(["box"]) == 0
    assert (project.labels / "a.txt").read_text(encoding="utf-8") == "0 0.200000 0.400000 0.200000 0.400000\n"
    assert cli.main(["visual"]) == 0
    assert (project.visual / "index.html").is_file()
    assert cli.main(["zip"]) == 0
    with zipfile.ZipFile(project.zip_path) as zf:
        assert sorted(zf.namelist()) == ["data.yaml", "images/a.png", "labels/a.txt"]
    assert cli.main(["zip", "--mask"]) == 0
    with zipfile.ZipFile(project.zip_path) as zf:
        assert zf.read("labels/a.txt") == b"0 0.1 0.2 0.3 0.2 0.3 0.6\n"

    # Changing data.yaml blocks box, visual and zip.
    project.data_yaml.write_text("names: [drain]\n", encoding="utf-8")
    for argv in (["box"], ["box", "--force"], ["visual"], ["zip"], ["zip", "--mask"]):
        assert cli.main(argv) == 1
        err = capsys.readouterr().err
        assert "pothole" in err and "drain" in err
        assert "restore datasets/data.yaml" in err
        assert "stop any anno mask that is still running" in err


@pytest.mark.parametrize(
    "argv",
    [
        ["box", "--f"],
        ["mask", "--thresh", "0.4"],
        ["preview", "--checkp", "x"],
        ["doctor", "--checkp", "x"],
        ["zip", "--m"],
    ],
)
def test_abbreviated_options_exit_2_and_leave_edited_label(project, monkeypatch, argv):
    project.data_yaml.write_text("names: [pothole]\n", encoding="utf-8")
    project.masks.mkdir(parents=True, exist_ok=True)
    project.classes_json.write_text('["pothole"]\n', encoding="utf-8")
    (project.masks / "a.txt").write_text("0 0.1 0.2 0.3 0.2 0.3 0.6\n", encoding="utf-8")
    (project.labels / "a.txt").write_text("edited\n", encoding="utf-8")
    monkeypatch.chdir(project.root)

    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == 2
    assert (project.labels / "a.txt").read_text(encoding="utf-8") == "edited\n"


def test_cli_mask_class_guard_mid_run_exits_1(project, monkeypatch, capsys, tmp_path):
    square_image(project.images / "a.png")
    square_image(project.images / "b.png")
    project.data_yaml.write_text("names: [pothole]\n", encoding="utf-8")
    ckpt = tmp_path / "sam3.pt"
    ckpt.write_bytes(b"x")
    calls = 0

    def swap_mid_run(image, phrase):
        nonlocal calls
        calls += 1
        if calls == 1:
            backup = tmp_path / "old"
            backup.mkdir()
            shutil.move(str(project.masks), str(backup / "masks"))
            project.masks.mkdir(parents=True)
            project.classes_json.write_text('["drain"]\n', encoding="utf-8")
        return finds_square(image, phrase)

    monkeypatch.chdir(project.root)
    monkeypatch.setattr("anno.detect.Sam3", lambda checkpoint: FakeSam(swap_mid_run))
    assert cli.main(["mask", "--checkpoint", str(ckpt)]) == 1
    err = capsys.readouterr().err
    assert "pothole" in err and "drain" in err
    assert "stop any anno mask that is still running" in err
    assert sorted(f.name for f in project.masks.iterdir()) == ["classes.json"]


def test_cli_mask_broken_cuda_prints_one_error_line_and_exits_1(project, monkeypatch, capsys, tmp_path):
    square_image(project.images / "a.png")
    square_image(project.images / "b.png")
    project.data_yaml.write_text("names: [pothole]\n", encoding="utf-8")
    ckpt = tmp_path / "sam3.pt"
    ckpt.write_bytes(b"x")

    class BrokenSam(FakeSam):
        def encode(self, image):
            self.encodes += 1
            raise torch.AcceleratorError("CUDA error: out of memory\nSticky error detected")

    monkeypatch.chdir(project.root)
    monkeypatch.setattr("anno.detect.Sam3", lambda checkpoint: BrokenSam())
    assert cli.main(["mask", "--checkpoint", str(ckpt)]) == 1
    lines = capsys.readouterr().err.strip().splitlines()
    assert len(lines) == 1
    assert lines[0] == (
        "error: CUDA stopped working at a.png (CUDA error: out of memory). "
        "0 of 2 images have a mask. Run anno mask again to continue. "
        "If it stops at a.png again, move that image out of datasets/images."
    )
