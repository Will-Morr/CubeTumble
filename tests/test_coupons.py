import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from cubetumble.validate import islands, overhangs

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_coupons import BED, GAP, coupons, layout  # noqa: E402

NAMES = ["tilt_00", "tilt_04", "tilt_06", "tilt_08", "tilt_10", "tilt_12", "tilt_15",
         "slope_08_14", "slope_08_05", "corner", "cube"]


@pytest.fixture(scope="module")
def meshes():
    return coupons()


def test_coupon_set(meshes):
    assert list(meshes) == NAMES


@pytest.mark.parametrize("name", NAMES)
def test_coupon_watertight_and_printable(meshes, name):
    m = meshes[name]
    assert m.is_watertight and m.is_winding_consistent and m.volume > 0
    assert m.area_faces[overhangs(m)].sum() < 1e-6
    assert islands(m) == []


def test_plate_fits_bed_with_gaps(meshes):
    placed = layout(meshes)
    lo = np.min([m.bounds[0] for m in placed.values()], axis=0)
    hi = np.max([m.bounds[1] for m in placed.values()], axis=0)
    assert np.all(lo[:2] >= -1e-9) and np.all(hi[:2] <= BED) and lo[2] == pytest.approx(0)
    for a, b in combinations(placed.values(), 2):
        gap = np.maximum(a.bounds[0, :2] - b.bounds[1, :2], b.bounds[0, :2] - a.bounds[1, :2])
        assert gap.max() >= GAP - 1e-9
