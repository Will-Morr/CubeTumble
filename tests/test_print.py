"""The print-ready part (mesh.build_print) is one watertight body standing on the bed."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from manifold3d import Manifold, Mesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
import build_random  # noqa: E402
from render_fitted_tower import corner_track  # noqa: E402
from cubetumble.mesh import build_print, ground_z  # noqa: E402


@pytest.mark.parametrize("arches,turns", [([8, 7, 6, 5, 4], "LLRR"), ([5, 6, 5], "RR"), ([5, 5, 5, 5], "RLR")])
def test_print_is_one_body_on_the_bed(arches, turns):
    s = 16.16
    track = corner_track(replace(build_random.C, s=s), build_random.CHUTE, arches, build_random.LIP * s / build_random.C.s, turns)
    m = build_print(track)
    assert m.is_watertight
    body = Manifold(Mesh(vert_properties=np.asarray(m.vertices, np.float32), tri_verts=np.asarray(m.faces, np.uint32)))
    assert len(body.decompose()) == 1  # no part only touching another (a seam) or floating
    assert abs(m.bounds[0, 2] - ground_z(track)) < 1e-6
