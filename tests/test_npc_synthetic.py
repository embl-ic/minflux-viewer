"""The synthetic NPC generator used by the particle-averaging tests."""

from __future__ import annotations

import numpy as np

from tests.npc_synthetic import _tilt_matrix, make_npc, make_set


def test_geometry_matches_the_truth():
    P, tid, truth = make_npc(diameter=100, separation=60, occupancy=1.0, blinks=4,
                             linkage=0.0, jitter_xy=0.5, jitter_z=0.5, seed=3)
    r = np.hypot(P[:, 0], P[:, 1])
    assert abs(np.median(r) - 50.0) < 1.0
    lower, upper = P[P[:, 2] < 0, 2], P[P[:, 2] >= 0, 2]
    assert abs((np.median(upper) - np.median(lower)) - 60.0) < 1.0
    assert truth["occupied"].all() and truth["n_blinks"] >= 16
    # one trace id per blink, locs_per_blink localizations each
    assert np.unique(tid).size == truth["n_blinks"]
    assert P.shape[0] == 4 * truth["n_blinks"]


def test_occupancy_is_random_per_particle_and_deterministic_per_seed():
    a = make_npc(occupancy=0.5, seed=11)
    b = make_npc(occupancy=0.5, seed=11)
    c = make_npc(occupancy=0.5, seed=12)
    np.testing.assert_array_equal(a[0], b[0])
    assert not np.array_equal(a[2]["occupied"], c[2]["occupied"])


def test_tilt_and_centre_are_the_stated_rigid_motion():
    centre = np.array([5.0, -7.0, 2.0])
    P, _t, _truth = make_npc(occupancy=1.0, linkage=0.0, jitter_xy=0.01, jitter_z=0.01,
                             separation=80, tilt_deg=30, azimuth=0.7, centre=centre, seed=1)
    R = _tilt_matrix(30, 0.7)
    axis = R @ [0.0, 0.0, 1.0]
    assert abs(np.degrees(np.arccos(axis[2])) - 30.0) < 1e-9
    assert abs(np.arctan2(axis[1], axis[0]) - 0.7) < 1e-9          # towards the azimuth
    Q = (R.T @ (P - centre).T).T                                   # undo the motion
    assert np.all(np.abs(np.abs(Q[:, 2]) - 40.0) < 0.1)            # two planes at ±40
    assert np.all(np.abs(np.hypot(Q[:, 0], Q[:, 1]) - 50.0) < 0.1)
    assert not np.all(np.abs(np.abs(P[:, 2] - centre[2]) - 40.0) < 0.1)   # really tilted


def test_blob_and_background_are_added_as_separate_traces():
    P0, t0, _ = make_npc(seed=5)
    P1, t1, _ = make_npc(seed=5, n_background=3, blob=dict(n_traces=10, sigma=4.0))
    assert P1.shape[0] == P0.shape[0] + (3 + 10) * 4
    assert np.unique(t1).size == np.unique(t0).size + 13


def test_make_set_varies_phase_within_one_period():
    s = make_set(6, seed=2, occupancy=0.8)
    phases = [t["phase"] for *_x, t in s]
    assert all(0 <= p < 2 * np.pi / 8 for p in phases) and len(set(phases)) == 6
