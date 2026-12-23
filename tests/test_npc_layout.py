"""Seeded NPC geometry exposes truth without moving any simulator draw."""

import hashlib
import json

import numpy as np
import pytest

from minflux_viewer.core import simulate

# Captured from the molecule generator before geometry was factored out. ``points`` holds the rows of
# ``_reference_rows`` in nm, not a hash of the coordinates: sine and cosine differ in the last digit
# between Windows, Linux and macOS (about 1e-13 nm here), and a hash turns that into a failure.
CASES = [{'config': 0,
  'params': {'n_pores': 12,
             'diameter_nm': 100.0,
             'ring_sep_nm': 50.0,
             'size_nm': 1000.0,
             'field_curvature': 0.0,
             'local_tilt_deg': 0.0},
  'n': 0,
  'seed': 1,
  'shape': [0, 3],
  'dtype': 'float64',
  'rng_state_sha256': 'bbf20e85af68e03fbdb1bc33596df563e494c405d5663212592e39a13ed586cb'},
 {'config': 0,
  'params': {'n_pores': 12,
             'diameter_nm': 100.0,
             'ring_sep_nm': 50.0,
             'size_nm': 1000.0,
             'field_curvature': 0.0,
             'local_tilt_deg': 0.0},
  'n': 128,
  'seed': 3,
  'shape': [128, 3],
  'dtype': 'float64',
  'points': [[47.4956016814, 182.180270773, 25.3477497325],
              [-233.341647062, -171.138067441, 24.1962207364],
              [-7.90461564888, 64.2565349299, -0.312096018552],
              [-10.9368903952, 32.9177473715, -0.622708323434],
              [244.789241514, 213.716704531, 24.6895748591]],
  'rng_state_sha256': 'dcf40c31a1c3f066eaedc801c16fabab2a3c5f43b5c3ce636423f8165b534431'},
 {'config': 0,
  'params': {'n_pores': 12,
             'diameter_nm': 100.0,
             'ring_sep_nm': 50.0,
             'size_nm': 1000.0,
             'field_curvature': 0.0,
             'local_tilt_deg': 0.0},
  'n': 1000,
  'seed': 17,
  'shape': [1000, 3],
  'dtype': 'float64',
  'points': [[-250.450763954, -259.477439807, 25.3386703037],
              [-164.351570248, 15.4314672497, 23.5911788362],
              [16.7979256082, 43.4644544842, 0.334472147345],
              [10.1088902472, 18.6580496431, 0.438049043849],
              [239.892947887, 230.807344531, 25.0287334318]],
  'rng_state_sha256': '57524e992fdf548938111dd0b4b257d01f2e24a3f77b504821a6376e53788de0'},
 {'config': 1,
  'params': {'n_pores': 12,
             'diameter_nm': 107.0,
             'ring_sep_nm': 80.0,
             'size_nm': 1000.0,
             'field_curvature': 0.3,
             'local_tilt_deg': 15.0},
  'n': 0,
  'seed': 1,
  'shape': [0, 3],
  'dtype': 'float64',
  'rng_state_sha256': '72a05fe26886ab4d23edefcb82d6809c833aed777daa46ea970fa8755808e27e'},
 {'config': 1,
  'params': {'n_pores': 12,
             'diameter_nm': 107.0,
             'ring_sep_nm': 80.0,
             'size_nm': 1000.0,
             'field_curvature': 0.3,
             'local_tilt_deg': 15.0},
  'n': 128,
  'seed': 3,
  'shape': [128, 3],
  'dtype': 'float64',
  'points': [[400.686220622, -59.0641209143, -113.393016744],
              [306.631504504, 222.780742899, -107.310013171],
              [-26.3319643434, 50.7169343093, -50.3911116739],
              [-20.6044356986, 21.4288923472, -24.7231665725],
              [248.675697522, 215.483907855, 70.0834689226]],
  'rng_state_sha256': '5b5564b22bc0d1f27b65187b28154aa85248e40c4280d2975204233ecd2d6a3b'},
 {'config': 1,
  'params': {'n_pores': 12,
             'diameter_nm': 107.0,
             'ring_sep_nm': 80.0,
             'size_nm': 1000.0,
             'field_curvature': 0.3,
             'local_tilt_deg': 15.0},
  'n': 1000,
  'seed': 17,
  'shape': [1000, 3],
  'dtype': 'float64',
  'points': [[144.510420183, 298.02482531, -87.0994567421],
              [-232.379587122, 324.187833923, -29.0508291922],
              [53.7532340139, 40.0853378863, -53.0104868987],
              [30.388113102, 20.3339096225, -26.0737533339],
              [252.011478084, 232.989126965, 74.4395385791]],
  'rng_state_sha256': 'a2fa3cf529e3c86698939f6bb79e61674df3201e5605b8e5b0c4078c27aa1074'},
 {'config': 2,
  'params': {'n_pores': 30,
             'diameter_nm': 110.0,
             'ring_sep_nm': 55.0,
             'size_nm': 250.0,
             'field_curvature': 0.0,
             'local_tilt_deg': 20.0},
  'n': 0,
  'seed': 1,
  'shape': [0, 3],
  'dtype': 'float64',
  'rng_state_sha256': 'ac097b95098ac0d2477f7e5ebb7e3fcc96158d690a3c9a12c6fca258defb7c22'},
 {'config': 2,
  'params': {'n_pores': 30,
             'diameter_nm': 110.0,
             'ring_sep_nm': 55.0,
             'size_nm': 250.0,
             'field_curvature': 0.0,
             'local_tilt_deg': 20.0},
  'n': 128,
  'seed': 3,
  'shape': [128, 3],
  'dtype': 'float64',
  'points': [[93.6522494855, 27.6902883495, -20.9521477102],
              [112.759101506, -82.3348301686, 18.0152858836],
              [13.6758776378, -48.6025041403, 1.47991995559],
              [4.24398793761, -26.3475621529, 1.91729335846],
              [79.5422784082, 87.7335005261, 29.7938533833]],
  'rng_state_sha256': '6b2026fc3546671409d2da89aabce8effb9d69f83bc18014ba2c150b5cbc8765'},
 {'config': 2,
  'params': {'n_pores': 30,
             'diameter_nm': 110.0,
             'ring_sep_nm': 55.0,
             'size_nm': 250.0,
             'field_curvature': 0.0,
             'local_tilt_deg': 20.0},
  'n': 1000,
  'seed': 17,
  'shape': [1000, 3],
  'dtype': 'float64',
  'points': [[-99.9378038237, -82.3719366282, 32.1273935797],
              [-57.6598984279, 125.030626498, 35.2314516402],
              [22.9976081952, -0.134291644207, -0.163656044427],
              [11.5946348814, 0.319006245847, 0.115351825307],
              [85.2622222411, 83.8824590175, 28.4823263978]],
  'rng_state_sha256': 'b2a006d7e271f631ce7b664a82472125a2324a3d3ac7feafd374cdab787abb5a'}]


def _reference_rows(points):
    """First and last molecule, mean, order-weighted mean and RMS: a moved, added or reordered molecule shows."""
    n = len(points)
    return np.array([points[0], points[-1], points.mean(axis=0), np.arange(1, n + 1) @ points / n**2,
                     np.sqrt((points**2).mean(axis=0))])


@pytest.mark.parametrize("case", CASES)
def test_seeded_npc_output_and_following_rng_state_are_unchanged(case):
    rng = np.random.default_rng(case["seed"])
    points = simulate.gen_npc(case["n"], case["params"], rng)
    assert list(points.shape) == case["shape"] and str(points.dtype) == case["dtype"]
    if case["n"]:
        np.testing.assert_allclose(_reference_rows(points), case["points"], rtol=0, atol=1e-8)
    state = json.dumps(rng.bit_generator.state, sort_keys=True).encode()
    assert hashlib.sha256(state).hexdigest() == case["rng_state_sha256"]


def test_layout_truth_has_the_actual_sites_and_a_right_handed_frame():
    params = dict(CASES[4]["params"])
    layout = simulate.npc_layout(params, np.random.default_rng(3))
    assert layout.sites.shape == (len(layout.centres), 16, 3)
    for c, u, v, z, sites in zip(layout.centres, layout.u, layout.v, layout.axes, layout.sites):
        basis = np.column_stack([u, v, z])
        np.testing.assert_allclose(basis.T @ basis, np.eye(3), atol=1e-14)
        assert np.linalg.det(basis) == pytest.approx(1)
        local = (sites - c) @ basis
        np.testing.assert_allclose(np.hypot(local[:, 0], local[:, 1]), params["diameter_nm"] / 2)
        np.testing.assert_allclose(local[:8, 2], -params["ring_sep_nm"] / 2)
        np.testing.assert_allclose(local[8:, 2], params["ring_sep_nm"] / 2)
    # A crowded field returns the actual count, never a fabricated requested count.
    crowded = simulate.npc_layout(CASES[-1]["params"], np.random.default_rng(17))
    assert len(crowded.centres) < CASES[-1]["params"]["n_pores"]
