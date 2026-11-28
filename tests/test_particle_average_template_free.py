"""Template-free averaging (analysis/particle_average.py): one consistent
objective, a seed-free start, honest stopping, and the NPC-assisted mode."""

from __future__ import annotations

import numpy as np

from minflux_viewer.analysis import particle_average as pa
from tests.npc_synthetic import make_npc, make_set

RING = {"tilt_max_deg": 30.0, "inter_min_nm": 30.0}
KW = dict(box_nm=150, pixel_nm=3, n_angles=24, sigma_nm=3, n_workers=1)


def _pores(k=10, seed=1, **kw):
    s = make_set(k, seed=seed, **{"occupancy": 0.7, **kw})
    return [P for P, _t, _x in s], [x for *_y, x in s]


def _max_sector(points) -> float:
    """Largest of 8 equal sectors' share of the points in the 35-70 nm annulus
    around the pooled XY median (0.125 = balanced)."""
    xy = points[:, :2] - np.median(points[:, :2], axis=0)
    r = np.hypot(xy[:, 0], xy[:, 1])
    th = np.arctan2(xy[r > 35, 1], xy[r > 35, 0])[r[r > 35] < 70]
    counts = np.bincount(((th + np.pi) // (np.pi / 4)).astype(int) % 8, minlength=8)
    return float(counts.max() / max(counts.sum(), 1))


def test_the_score_never_decreases():
    parts, _ = _pores(10, seed=2)
    res = pa.average_template_free(parts, n_iter=8, tol=0.0, **KW)
    h = res["score_history"]
    assert len(h) == 8 and res["status"] == pa.STOP_LIMIT
    assert all(b >= a - 1e-12 for a, b in zip(h, h[1:]))


def test_a_fixed_point_ends_the_run():
    parts, _ = _pores(10, seed=3)
    res = pa.average_template_free(parts, n_iter=50, tol=1e-12, **KW)
    assert res["status"] == pa.STOP_FIXED and res["converged"]
    assert res["iterations"] < 50


def test_a_decrease_is_a_fault_and_the_best_iterate_is_returned(monkeypatch):
    parts, _ = _pores(8, seed=4)
    real = pa._align_all
    calls = {"n": 0}

    def worse_third(*args, **kwargs):
        trans, infos = real(*args, **kwargs)
        calls["n"] += 1
        if calls["n"] == 3:                     # pretend the third pass scored worse
            trans = [(t[0], t[1], t[2], t[3] * 0.5) for t in trans]
        return trans, infos

    monkeypatch.setattr(pa, "_align_all", worse_third)
    res = pa.average_template_free(parts, n_iter=10, tol=0.0, **KW)
    h = res["score_history"]
    assert res["status"] == pa.STOP_DECREASE and not res["converged"]
    assert len(h) == 3 and h[2] < h[1]
    assert np.isclose(np.mean(res["scores"]), max(h))          # the best iterate's transforms


def test_the_start_depends_on_no_single_particle():
    """Seed-free: the start is the rotational average of all particles, the
    same whatever their order, and rotation-invariant."""
    parts, _ = _pores(9, seed=5)
    field = pa._Field(150, 3, 3)
    prepared = [pa.center_particle(p) for p in parts]
    a = pa._rotational_start(prepared, field)
    b = pa._rotational_start(prepared[::-1], field)
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)
    np.testing.assert_allclose(a, np.rot90(a), rtol=0, atol=1e-12)


def test_a_dense_blob_does_not_set_the_reference_for_everyone():
    """Known truth: sparse pores with centring errors, plus a dense compact blob
    -- the densest particle, which the former start used as the reference. In
    generic mode nothing excludes it. Each pore's true centre, carried through
    preparation and alignment, lands within 10 nm of the others' (90th
    percentile). Measured on this set: the former seeded, unnormalised update
    gave 74.5 nm, this one 3.8 nm."""
    s = make_set(16, seed=6, occupancy=0.6, centre_sigma=6.0)
    parts = [P for P, _t, _x in s]
    centres = [x["centre"] for *_y, x in s]
    blob = make_npc(seed=9, occupancy=0.0, blob=dict(n_traces=300, sigma=4.0))[0]
    blob = blob[np.hypot(blob[:, 0], blob[:, 1]) < 20]
    assert blob.shape[0] > max(p.shape[0] for p in parts)
    res = pa.average_template_free(parts + [blob], n_iter=20, tol=1e-6, **KW)
    mats = res["candidate_transforms"][:16]
    final = np.array([(M @ np.r_[c, 1.0])[:2] for M, c in zip(mats, centres)])
    spread = np.hypot(*(final - np.median(final, axis=0)).T)
    assert np.percentile(spread, 90) < 10.0


def test_the_npc_assisted_mode_balances_the_corners():
    """Uniform occupancy on average, random per particle: the generic reference
    can gather the bright corners into one sector; the 8-fold reference keeps
    the sectors balanced. Each particle is still pooled once."""
    parts, _ = _pores(30, seed=7, occupancy=0.5, separation=0.0)
    generic = pa.average_template_free(parts, n_iter=10, tol=1e-6, **KW)
    assisted = pa.average_template_free(parts, n_iter=10, tol=1e-6, reference_symmetry=8,
                                        rotation_period_deg=45.0, **KW)
    assert assisted["reference_symmetry"] == 8 and generic["reference_symmetry"] is None
    assert _max_sector(assisted["points"]) < 0.18
    assert assisted["points"].shape[0] == sum(p.shape[0] for p in parts)
    ref = assisted["template"]
    np.testing.assert_allclose(ref, np.rot90(ref), rtol=0, atol=1e-9 * ref.max())


def test_an_excluded_particle_never_trains_the_npc_assisted_reference():
    parts, _ = _pores(6, seed=8)
    blob = make_npc(seed=9, occupancy=0.0, blob=dict(n_traces=200, sigma=4.0))[0]
    blob = blob[np.hypot(blob[:, 0], blob[:, 1]) < 20]
    kw = dict(n_iter=4, tol=0.0, reference_symmetry=8, rotation_period_deg=45.0,
              correct_tilt=True, tilt_axis="ring", ring_options=RING, **KW)
    base = pa.average_template_free(parts, **kw)
    withx = pa.average_template_free(parts + [blob], **kw)
    assert withx["table"][6]["qc"].startswith("compact")
    np.testing.assert_allclose(withx["template"], base["template"], rtol=0, atol=1e-12)
    np.testing.assert_allclose([t[:3] for t in withx["transforms"][:6]],
                               [t[:3] for t in base["transforms"]], atol=1e-12)
    assert withx["score_history"] == base["score_history"]
