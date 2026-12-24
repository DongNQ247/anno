import pytest
from conftest import square_image

from anno import check
from anno.project import Project, init


@pytest.fixture(autouse=True)
def clean_checkpoint_env(monkeypatch):
    monkeypatch.delenv("SAM3_CHECKPOINT", raising=False)


def results(p, checkpoint=None, cuda=(True, 8)):
    items = check.check(p, checkpoint, cuda=lambda: cuda)
    return items, {c.name: c for c in items}


def test_check_order_and_all_ok(project, tmp_path):
    ckpt = tmp_path / "sam3.pt"
    ckpt.write_bytes(b"x")
    project.data_yaml.write_text("names: [pothole, manhole]\n", encoding="utf-8")
    square_image(project.images / "a.png")
    items, by_name = results(project, str(ckpt), cuda=(True, 4))
    assert [c.name for c in items] == ["gpu", "checkpoint", "data.yaml", "images"]
    assert all(c.status == "ok" for c in items)
    assert "2 classes" in by_name["data.yaml"].message
    assert "1 image" in by_name["images"].message


def test_gpu_checks(project, tmp_path):
    ckpt = tmp_path / "sam3.pt"
    ckpt.write_bytes(b"x")
    _, by_name = results(project, str(ckpt), cuda=(False, 0))
    assert by_name["gpu"].status == "fail"
    _, by_name = results(project, str(ckpt), cuda=(True, 3))
    assert by_name["gpu"].status == "warn"
    _, by_name = results(project, str(ckpt), cuda=(True, 4))
    assert by_name["gpu"].status == "ok"


def test_checkpoint_missing_and_unset(project, tmp_path):
    _, by_name = results(project, None)
    assert by_name["checkpoint"].status == "fail"
    assert "--checkpoint" in by_name["checkpoint"].message and "SAM3_CHECKPOINT" in by_name["checkpoint"].message

    missing = tmp_path / "nope.pt"
    _, by_name = results(project, str(missing))
    assert by_name["checkpoint"].status == "fail" and str(missing) in by_name["checkpoint"].message


def test_data_yaml_right_after_init_and_invalid(tmp_path):
    p = Project(tmp_path)
    init(p)
    ckpt = tmp_path / "sam3.pt"
    ckpt.write_bytes(b"x")
    _, by_name = results(p, str(ckpt))
    assert by_name["data.yaml"].status == "fail"
    assert "datasets/data.yaml" in by_name["data.yaml"].message
    assert "pothole" in by_name["data.yaml"].message

    p.data_yaml.write_text("names: {1: pothole}\n", encoding="utf-8")
    _, by_name = results(p, str(ckpt))
    assert by_name["data.yaml"].status == "fail"
    assert "0..0" in by_name["data.yaml"].message


def test_images_missing_and_empty(project, tmp_path):
    ckpt = tmp_path / "sam3.pt"
    ckpt.write_bytes(b"x")
    _, by_name = results(project, str(ckpt))
    assert by_name["images"].status == "warn"

    project.images.rmdir()
    _, by_name = results(project, str(ckpt))
    assert by_name["images"].status == "fail"


def test_raising_check_becomes_fail_and_others_still_run(project, tmp_path):
    ckpt = tmp_path / "sam3.pt"
    ckpt.write_bytes(b"x")
    project.data_yaml.write_text("names: [pothole]\n", encoding="utf-8")
    square_image(project.images / "a.png")

    def boom():
        raise RuntimeError("driver exploded")

    items = check.check(project, str(ckpt), cuda=boom)
    assert [c.name for c in items] == ["gpu", "checkpoint", "data.yaml", "images"]
    assert items[0].status == "fail" and "driver exploded" in items[0].message
    assert items[1].status == "ok"
    assert items[2].status == "ok"
    assert items[3].status == "ok"
