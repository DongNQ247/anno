"""Pin the tiling and floor that existing caches depend on.

If a test here fails, a change would silently disagree with files already in work/cache/.
"""

import hashlib
import json

from sam3_find import detect, geometry
from sam3_find.geometry import is_cut, tiles


def _sha(payload) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def test_sam3_tiling_is_unchanged():
    digest = _sha(
        {
            "overlap": geometry.OVERLAP,
            "floor": detect.FLOOR,
            "tiles": tiles(1000, 500, 2, 2),
            "cut": [
                is_cut((0, 10, 50, 50), (444, 0, 1000, 278), 1000, 500),
                is_cut((0, 0, 50, 50), (0, 0, 556, 278), 1000, 500),
                is_cut((10, 10, 555, 50), (0, 0, 556, 278), 1000, 500),
            ],
        }
    )
    assert digest == "13622c0e2deea132a09955fbe8fa156b0e06180aefc4dab8c0bb35f78aac8d03", (
        "SAM3 raw boxes would differ: add a version to the cache key in detect.py, then update this hash"
    )
