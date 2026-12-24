import pytest

from anno.geometry import Det
from anno.labels import read_masks, write_masks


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
    ],
)
def test_read_masks_reports_file_line_and_reason(tmp_path, content, expected_line, reason):
    path = tmp_path / "broken.txt"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError) as exc:
        read_masks(path, 2)
    msg = str(exc.value)
    assert "broken.txt" in msg and expected_line in msg and reason in msg
