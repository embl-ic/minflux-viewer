"""Seeded NPC geometry exposes truth without moving any simulator draw."""

import hashlib
import json

import numpy as np
import pytest

from minflux_viewer.core import simulate

# Captured from the molecule generator before geometry was factored out.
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
  'points_sha256': 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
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
  'points_sha256': '7fac5da2c3d0af4ba9e7b1862ee83fbfedc1784c3206bea17cde5c7b8599ae32',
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
  'points_sha256': 'f9efd1c8aefc650953546de644db6a16419b02013506d03f6c264f5c4e7ee2d6',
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
  'points_sha256': 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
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
  'points_sha256': 'efdb2e24e871c06521be636115920a866196e34076ab4127e665893f2edc7552',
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
  'points_sha256': 'daeb73244b4d452397809ebeaa9d20f484127d93476e2a80f430489742cc3f56',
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
  'points_sha256': 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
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
  'points_sha256': 'bd5b9ea30ed01cc65c14cdb65bc1b750776f00dce354381e42515b7095dd310d',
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
  'points_sha256': '3732b11e025a90f432f15e6eabeebed0c5b44a25d9e0512fe7b8f96f81ce292a',
  'rng_state_sha256': 'b2a006d7e271f631ce7b664a82472125a2324a3d3ac7feafd374cdab787abb5a'}]


@pytest.mark.parametrize("case", CASES)
def test_seeded_npc_output_and_following_rng_state_are_unchanged(case):
    rng = np.random.default_rng(case["seed"])
    points = simulate.gen_npc(case["n"], case["params"], rng)
    assert list(points.shape) == case["shape"] and str(points.dtype) == case["dtype"]
    assert hashlib.sha256(points.astype("<f8").tobytes()).hexdigest() == case["points_sha256"]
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
