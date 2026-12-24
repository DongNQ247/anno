import pytest
from PIL import Image, ImageDraw

from anno.project import Project


@pytest.fixture
def project(tmp_path):
    p = Project(tmp_path)
    for folder in (p.images, p.labels, p.cache, p.preview):
        folder.mkdir(parents=True, exist_ok=True)
    return p


class FakeSam:
    """Detections by (phrase, tile size); `encodes`, `finds`, `loads` and `frees` count model calls."""

    signature = "fake"

    def __init__(self, answer=lambda image, phrase: []):
        self.answer = answer
        self.encodes = self.finds = self.loads = self.frees = 0

    def load(self):
        self.loads += 1

    def encode(self, image):
        self.encodes += 1
        return image

    def find(self, state, phrase):
        self.finds += 1
        return self.answer(state, phrase)

    def free_memory(self):
        self.frees += 1


def rect_poly(box):
    x0, y0, x1, y1 = box
    return ((float(x0), float(y0)), (float(x1), float(y0)), (float(x1), float(y1)), (float(x0), float(y1)))


@pytest.fixture
def fake_sam():
    return FakeSam()


@pytest.fixture
def image_file(tmp_path):
    path = tmp_path / "img.jpg"
    Image.new("RGB", (1000, 500)).save(path)
    return path


def square_image(path, square=True):
    img = Image.new("RGB", (1000, 500))
    if square:
        ImageDraw.Draw(img).rectangle([100, 100, 149, 149], fill="white")
    img.save(path, "PNG")
