"""Double-ring axis + midplane estimator (analysis/ring_axis.py).

The cases PCA gets wrong are the point: two rings further apart than √2·R, unequal
ring occupancy, and axial background.
"""

from __future__ import annotations

import numpy as np

from minflux_viewer.analysis import npc_geomfit as gf
from minflux_viewer.analysis import particle_average as pa
from minflux_viewer.analysis import ring_axis as ra
from minflux_viewer.analysis.geometry import rotation_a_to_b

OFFSET = np.array([3.0, -4.0, 7.0])


def _npc(*, diameter=100.0, inter=78.0, rim=2.0, per=25, seed=12, tilt=0.0, az=0.0,
         phase=0.12, frac_upper=0.5, n_background=0):
    rng = np.random.default_rng(seed)
    pts = []
    for c in gf.npc_corner_centers(diameter / 2.0, inter, phase):
        k = int(round(2 * per * (frac_upper if c[2] > 0 else 1.0 - frac_upper)))
        pts.append(rng.normal(c, rim, (k, 3)))
    P = np.vstack(pts)
    if n_background:
        P = np.vstack([P, np.column_stack([rng.uniform(-75, 75, n_background),
                                           rng.uniform(-75, 75, n_background),
                                           rng.uniform(-400, 400, n_background)])])
    n = ra.tilt_vector_normal(tilt * np.cos(az), tilt * np.sin(az))
    return (rotation_a_to_b([0.0, 0.0, 1.0], n) @ P.T).T + OFFSET, n


def _angle_deg(a, b) -> float:
    return float(np.degrees(np.arccos(np.clip(abs(float(np.dot(a, b))), 0.0, 1.0))))


def test_pca_turns_a_wide_double_ring_on_its_side_ring_axis_does_not():
    # separation 78 nm > √2 · 50 nm: the PCA smallest-variance axis is lateral
    P, n_true = _npc()
    assert pa.estimate_tilt_normal(P)[1] > 80.0
    fit = ra.fit_double_ring(P)
    assert fit["ok"]
    assert _angle_deg(fit["normal"], n_true) < 1.5
    assert abs(2 * fit["radius"] - 100.0) < 3.0
    assert abs(fit["inter"] - 78.0) < 3.0
    np.testing.assert_allclose(fit["center"], OFFSET, atol=2.0)


def test_tilted_double_ring_axis_recovered():
    P, n_true = _npc(inter=60.0, rim=5.0, tilt=25.0, az=0.7, seed=3)
    fit = ra.fit_double_ring(P)
    assert _angle_deg(fit["normal"], n_true) < 2.0
    assert abs(fit["tilt_deg"] - 25.0) < 2.0
    np.testing.assert_allclose(fit["center"], OFFSET, atol=2.5)


def test_unequal_occupancy_midplane_is_not_the_centroid():
    # 80 % of the points on the upper ring: the centroid sits 0.3·d above the
    # midplane, the fitted midplane does not move
    P, _n = _npc(inter=80.0, rim=5.0, frac_upper=0.8, seed=5)
    assert P[:, 2].mean() - OFFSET[2] > 20.0
    fit = ra.fit_double_ring(P)
    assert abs(fit["center"][2] - OFFSET[2]) < 3.0
    assert abs(fit["inter"] - 80.0) < 4.0
    assert fit["tilt_deg"] < 2.0


def test_axial_background_does_not_steer_the_axis():
    P, _n = _npc(inter=80.0, rim=5.0, n_background=30, seed=6)
    assert pa.estimate_tilt_normal(P)[1] > 45.0               # PCA is lost
    fit = ra.fit_double_ring(P)
    assert fit["tilt_deg"] < 3.0
    assert fit["n_inliers"] < fit["n"]                       # background left out
    assert abs(fit["center"][2] - OFFSET[2]) < 3.0


def test_single_ring_has_small_separation():
    P, _n = _npc(inter=0.0, rim=4.0, seed=7)
    fit = ra.fit_double_ring(P)
    assert fit["inter"] < 10.0 and fit["tilt_deg"] < 3.0
    assert abs(2 * fit["radius"] - 100.0) < 3.0


def test_separation_floor_keeps_split_corners_a_flat_double_ring():
    # Six of sixteen corners labelled, noisily: three on the lower ring (135/180/
    # 225°) and three on the upper (45/135/315°). Read as one ring, the axis tilts
    # and the separation collapses; asserting two rings keeps the flat reading.
    rng = np.random.default_rng(24)
    corners = gf.npc_corner_centers(50.0, 60.0, 0.0)
    keep = rng.choice(16, 6, replace=False)
    assert sorted(keep.tolist()) == [3, 4, 5, 9, 11, 15]
    P = np.vstack([rng.normal(corners[k], 7.0, (6, 3)) for k in keep])
    free = ra.fit_double_ring(P)
    assert free["tilt_deg"] > 15.0 and free["inter"] < 45.0, \
        "precondition: without a floor this particle reads as a tilted single ring"
    fit = ra.fit_double_ring(P, inter_min_nm=45.0)
    assert fit["tilt_deg"] < 5.0
    assert abs(fit["inter"] - 60.0) < 6.0


def test_fixed_axis_and_too_few_points():
    P, _n = _npc(tilt=20.0, az=1.0, inter=50.0, rim=4.0, seed=8)
    flat = ra.fit_double_ring(P, axis=(0.0, 0.0, 1.0))
    assert flat["tilt_deg"] == 0.0 and flat["ok"]
    assert ra.fit_double_ring(P[:5])["ok"] is False
    assert ra.fit_double_ring(np.zeros((4, 2)))["ok"] is False


def test_untilt_matrix_maps_to_the_ring_frame():
    P, _n = _npc(inter=60.0, rim=3.0, tilt=18.0, az=-2.0, phase=0.0, seed=9)
    fit = ra.fit_double_ring(P)
    Q = pa.apply_particle_transform(P, ra.untilt_matrix(fit))
    assert abs(np.median(np.hypot(Q[:, 0], Q[:, 1])) - 50.0) < 2.0
    assert abs(np.median(np.abs(Q[:, 2])) - 30.0) < 2.0
    assert abs(np.median(Q[:, 2])) < 3.0


def test_two_level_is_exact_and_respects_the_floor():
    z = np.sort(np.array([-41.0, -40.0, -39.0, 39.0, 40.0, 41.0, 42.0]))
    assert ra._two_level(z) == (-40.0, 40.0)
    lo, hi = ra._two_level(np.sort(np.array([-1.0, 0.0, 1.0, 2.0])), h_min=30.0)
    assert hi - lo == 30.0
