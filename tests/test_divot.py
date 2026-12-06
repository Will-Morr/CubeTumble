import numpy as np
import pytest
import trimesh
from trimesh.intersections import mesh_plane

from cubetumble.mesh import leg_solid
from cubetumble.path import Dims, Leg, Track
from cubetumble.corner import Chute
from cubetumble.profile import chain, valleys
from cubetumble.segment import DEFAULT, Segment, endpoint

S, TH = DEFAULT.s, np.radians(8)
R = Dims().divot * S


@pytest.fixture(scope="module")
def leg():
    tilts = np.full(4, TH)
    track = Track(DEFAULT, Chute(), Dims(), [], [Leg(np.zeros(3), np.array([1.0, 0]), Segment(*endpoint(tilts, S), tilts, "t"))], 4.0)
    m = leg_solid(track.legs[0], track, -20.0, lip=4.0).to_mesh()
    return trimesh.Trimesh(m.vert_properties[:, :3], m.tri_verts, process=False), tilts


def top(mesh, y):
    """Highest surface z along x in the vertical plane at lateral y, sampled from valley 0 to the last valley."""
    seg = mesh_plane(mesh, [0, 1, 0], [0, y, 0])[:, :, [0, 2]]
    xs = np.linspace(0.05, valleys(np.full(4, TH), S)[-1, 0] - 0.05, 600)
    z = np.full(len(xs), -np.inf)
    for (x0, z0), (x1, z1) in seg:
        if abs(x1 - x0) < 1e-12:
            continue
        k = (xs - x0) / (x1 - x0)
        ok = (k >= 0) & (k <= 1)
        z[ok] = np.maximum(z[ok], z0 + k[ok] * (z1 - z0))
    return xs, z


def test_leg_is_cube_wide_with_no_walls(leg):
    m, tilts = leg
    assert m.is_watertight
    assert np.allclose(m.bounds[:, 1], [-S / 2, S / 2])
    line = chain(tilts, S, n=2001)
    assert m.bounds[1, 2] <= line[:, 1].max() + 1e-6  # nothing rises above the arch crests


def test_edges_keep_the_plain_catenary(leg):
    m, tilts = leg
    line = chain(tilts, S, n=4001)
    for y in (-S / 2 + 1e-3, S / 2 - 1e-3):
        xs, z = top(m, y)
        assert np.max(np.abs(z - np.interp(xs, *line.T))) < 0.02


def test_centerline_recessed_on_leading_flanks_only(leg):
    m, tilts = leg
    line, v = chain(tilts, S, n=4001), valleys(tilts, S)
    xs, z = top(m, 0.0)
    dz = np.interp(xs, *line.T) - z
    assert dz.min() > -0.02  # never proud of the plain surface
    # Arch-local position: < 0.5 is the trailing (uphill) half, > 0.5 the leading half.
    u = np.interp(xs, v[:, 0], np.arange(len(v))) % 1
    assert np.max(dz[u < 0.45]) < 0.02
    last = xs > v[-2, 0]  # the run-out's last arch is plain (mesh.leg_pieces with a lip)
    lead = dz[(u > 0.8) & (u < 0.98) & ~last]
    assert lead.min() > 0.1 and lead.max() < R * 1.5
    assert np.max(np.abs(dz[last])) < 0.02
