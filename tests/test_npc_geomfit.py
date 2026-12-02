"""Canonical NPC geometry-fit averager (analysis/npc_geomfit.py).

Pure NumPy/SciPy — a direct maximum-likelihood fit of an 8-corner two-ring model
to a particle's raw 3-D points (no sub-unit detection / ring pre-assignment).
"""

from __future__ import annotations

import numpy as np

from minflux_viewer.analysis import npc_geomfit as gf


def _make_npc(*, diameter=100.0, inter=40.0, rim=6.0, sym=8, per=40,
              tilt_deg=0.0, az=0.0, phase=0.0, center=(0.0, 0.0, 0.0), seed=0):
    rng = np.random.default_rng(seed)
    corners = gf.npc_corner_centers(diameter / 2.0, inter, phase, sym)
    pts = np.vstack([rng.normal(c, rim, (per, 3)) for c in corners])
    if tilt_deg:
        tr = np.deg2rad(tilt_deg)
        n = np.array([np.sin(tr) * np.cos(az), np.sin(tr) * np.sin(az), np.cos(tr)])
        pts = (gf.rotation_a_to_b([0, 0, 1], n) @ pts.T).T
    return pts + np.asarray(center, float)


def test_corner_centers_geometry():
    c = gf.npc_corner_centers(50.0, 40.0, 0.0, 8)
    assert c.shape == (16, 3)
    assert np.allclose(np.hypot(c[:, 0], c[:, 1]), 50.0)
    assert np.allclose(np.abs(c[:, 2]), 20.0)                 # two planes at ±inter/2
    single = gf.npc_corner_centers(50.0, 0.0, 0.0, 8)
    assert single.shape == (8, 3) and np.allclose(single[:, 2], 0.0)


def test_fit_recovers_diameter_inter_rim():
    fit = gf.fit_npc_model(_make_npc(diameter=100, inter=40, rim=6, seed=1),
                           max_iter=6000, max_fev=12000)
    assert fit["ok"]
    assert abs(fit["diameter"] - 100) < 10
    assert abs(fit["inter"] - 40) < 10
    assert abs(fit["rim"] - 6) < 4
    assert fit["gof"] > 0.6


def test_fit_recovers_tilt():
    fit = gf.fit_npc_model(_make_npc(diameter=110, inter=50, rim=5, tilt_deg=25, az=0.7, seed=2))
    assert fit["ok"]
    assert abs(fit["tilt_deg"] - 25) < 8
    assert abs(fit["diameter"] - 110) < 10


def test_single_ring_when_inter_zero():
    fit = gf.fit_npc_model(_make_npc(diameter=90, inter=0.0, rim=6, seed=3),
                           inter_bounds=(0.0, 80.0))
    assert fit["ok"]
    assert fit["inter"] < 15                                  # collapses toward one ring
    assert abs(fit["diameter"] - 90) < 10


def test_align_to_canonical_flattens_and_scales():
    P = _make_npc(diameter=100, inter=40, rim=4, tilt_deg=20, az=1.0, phase=0.3, seed=4)
    fit = gf.fit_npc_model(P)
    A = gf.align_to_canonical(P, fit)
    assert abs(np.median(np.abs(A[:, 2])) - 20) < 8           # two rings near ±20
    assert abs(np.median(np.hypot(A[:, 0], A[:, 1])) - 50) < 8  # radius ~50


def test_canonical_transform_matrix_matches_align_to_canonical():
    from minflux_viewer.analysis.particle_average import apply_particle_transform

    P = _make_npc(diameter=100, inter=40, rim=4, tilt_deg=22, az=1.0, phase=0.3, seed=7)
    fit = gf.fit_npc_model(P)
    M = gf.canonical_transform_matrix(fit)
    assert M.shape == (4, 4)
    # applying the 4×4 == the align_to_canonical operation (so it can be replayed
    # onto other overlay channels)
    got = apply_particle_transform(P, M)
    want = gf.align_to_canonical(P, fit)
    assert np.allclose(got, want, atol=1e-6)


def test_average_geomfit_particle_transforms_parallel_and_replayable():
    from minflux_viewer.analysis.particle_average import pool_transformed

    good = [_make_npc(diameter=100, inter=40, rim=5, tilt_deg=t, az=a, phase=p, seed=i)
            for i, (t, a, p) in enumerate([(0, 0.0, 0.1), (15, 0.7, 0.2), (25, 1.5, 0.05)])]
    tiny = np.zeros((3, 3))                                    # too few points → fit fails
    parts = good + [tiny]
    res = gf.average_npc_geomfit(parts, min_gof=-10.0)

    mats = res["particle_transforms"]
    assert len(mats) == len(parts)                            # parallel to particles
    for r, m in zip(res["table"], mats):
        assert (m is not None) == bool(r["accepted"])         # matrix iff accepted
        if m is not None:
            assert np.asarray(m).shape == (4, 4)
    assert mats[-1] is None                                    # the failed particle
    # replaying each accepted particle's matrix onto its own points reproduces the
    # reference pooled average — the basis for multi-channel replay
    ref_pool = pool_transformed(parts, mats)
    assert np.allclose(ref_pool, res["average_loc"], atol=1e-6)


def test_average_geomfit_table_and_aligned_parallel():
    rng = np.random.default_rng(5)
    parts = [_make_npc(diameter=100 + rng.normal(0, 3), inter=40, rim=5,
                       tilt_deg=rng.uniform(0, 20), az=rng.uniform(0, 6.28),
                       phase=rng.uniform(0, 0.78), seed=i) for i in range(8)]
    res = gf.average_npc_geomfit(parts, min_gof=-10.0)
    assert res["n_particles"] == 8
    assert len(res["table"]) == len(res["fits"]) == len(res["aligned"]) == 8
    for r in res["table"]:
        for k in ("particle", "n_locs", "diameter", "inter", "rim", "tilt",
                  "phase", "gof", "rmse", "accepted"):
            assert k in r
    diams = [r["diameter"] for r in res["table"] if np.isfinite(r["diameter"])]
    assert diams and abs(np.median(diams) - 100) < 10         # recovers the ~100 nm diameter
    assert res["average_loc"].shape[0] > 0
    # subset re-pool is a plain vstack of the cached aligned arrays
    sub = np.vstack([np.asarray(res["aligned"][i])[:, :3] for i in (0, 2, 4)
                     if res["aligned"][i] is not None])
    assert sub.shape[0] > 0


def test_subunit_init_detects_corners_and_recovers():
    # each corner = several repeated blinks (traces), each a tight cluster of
    # correlated locs at ~localization precision — the realistic MINFLUX case.
    rng = np.random.default_rng(1)
    corners = gf.npc_corner_centers(105 / 2.0, 45.0, 0.0, 8)
    pts, tid, k = [], [], 0
    for c in corners:
        for _ in range(4):
            pts.append(rng.normal(c, 1.5, (12, 3)))       # a blink at the corner
            tid.append(np.full(12, k)); k += 1
    P, t = np.vstack(pts), np.concatenate(tid)

    units = gf._subunit_centers(P, t)
    assert units is not None and units.shape[0] >= 6      # LoG sub-units detected
    fit = gf.fit_npc_model(P, init_points=P, init_tid=t, subunit_init=True)
    assert fit["ok"] and abs(fit["diameter"] - 105) < 10 and abs(fit["inter"] - 45) < 12
    # fallback: no tid → no sub-units, moment init still fits
    assert gf._subunit_centers(P, None) is None
    assert gf.fit_npc_model(P, subunit_init=True, init_tid=None,
                            max_iter=6000, max_fev=12000)["ok"]


def test_wide_double_ring_is_not_turned_on_its_side():
    """Separation 78 nm > √2·R: the PCA start used to put the axis in the ring
    plane and the fit converged to a wrong pore (D 119, inter 22, tilt 45°) that
    still passed GoF 0.3. The double-ring start recovers it at the default budget."""
    rng = np.random.default_rng(12)
    pts = np.vstack([rng.normal(c, 2, (25, 3)) for c in gf.npc_corner_centers(50, 78, .12)])
    fit = gf.fit_npc_model(pts, subunit_init=False)
    assert fit["ok"]
    assert abs(fit["diameter"] - 100) < 2
    assert abs(fit["inter"] - 78) < 2
    assert fit["tilt_deg"] < 2
    assert fit["gof"] > 0.95
    assert fit["at_bound"] == ""


def test_every_start_is_reported_and_the_best_likelihood_wins():
    P = _make_npc(diameter=100, inter=60, rim=4, tilt_deg=20, az=1.2, seed=11)
    fit = gf.fit_npc_model(P, subunit_init=False)
    labels = [s["start"] for s in fit["starts"]]
    assert labels[0] == "ring axis" and "+Z" in labels        # tilted: both starts run
    assert fit["start"] in labels
    finite = [s["nll"] for s in fit["starts"] if np.isfinite(s["nll"])]
    assert fit["nll"] <= min(finite) + gf._SAME_OPTIMUM_NATS / fit["n"] + 1e-12
    assert abs(fit["tilt_deg"] - 20) < 3
    # a flat pore needs only one axis (the searched axis is already +Z): its value
    # start and the same half a symmetry period on
    flat = gf.fit_npc_model(_make_npc(inter=60, rim=4, seed=12), subunit_init=False)
    assert [s["start"] for s in flat["starts"]] == ["ring axis", "ring axis, half period"]
    assert flat["tilt_deg"] < 2


def test_zero_tilt_is_an_interior_point():
    """Tilt is a 2-vector: a flat pore converges at tilt ≈ 0 without being pinned
    at a bound (the polar parametrisation made 0 an unreachable corner)."""
    fit = gf.fit_npc_model(_make_npc(diameter=100, inter=50, rim=4, seed=13), subunit_init=False)
    assert fit["ok"] and fit["tilt_deg"] < 1.5
    assert "tilt" not in fit["at_bound"]


def test_tilt_max_zero_keeps_the_axis_on_z():
    fit = gf.fit_npc_model(_make_npc(diameter=100, inter=50, rim=4, tilt_deg=10, seed=14),
                           subunit_init=False, tilt_max_deg=0.0)
    assert fit["ok"] and fit["tilt_deg"] == 0.0
    assert [s["start"] for s in fit["starts"]] == ["+Z", "+Z, half period"]


def test_separation_pinned_at_its_bound_is_flagged():
    # apparent separation 95 nm (e.g. an uncorrected axial scale) vs the 80 nm cap
    P = _make_npc(diameter=100, inter=95, rim=4, seed=15)
    fit = gf.fit_npc_model(P, subunit_init=False, inter_bounds=(0.0, 80.0))
    assert "inter max" in fit["at_bound"]
    row = gf.average_npc_geomfit([P], subunit_init=False, inter_bounds=(0.0, 80.0),
                                 min_gof=-10)["table"][0]
    assert "inter max" in row["at_bound"] and row["start"]
    free = gf.fit_npc_model(P, subunit_init=False, inter_bounds=(0.0, 120.0))
    assert free["ok"] and abs(free["inter"] - 95) < 4 and free["at_bound"] == ""


def test_too_few_points_safe():
    assert gf.fit_npc_model(np.zeros((5, 3)))["ok"] is False
    assert gf.average_npc_geomfit([])["n_accepted"] == 0


def test_budget_exhaustion_is_not_a_successful_fit():
    points = _make_npc(per=4, rim=1, seed=17)
    fit = gf.fit_npc_model(points, subunit_init=False, max_iter=1, max_fev=1)
    assert fit["candidate_valid"]
    assert not fit["converged"]
    assert not fit["ok"]
    assert fit["optimizer_status"] == 1
    assert fit["nfev"] == 1
    assert "evaluations" in fit["optimizer_message"]
    result = gf.average_npc_geomfit([points], subunit_init=False,
                                   max_iter=1, max_fev=1, min_gof=-100)
    assert result["n_accepted"] == 0
    assert result["aligned"] == [None]
    assert result["particle_transforms"] == [None]
    row = result["table"][0]
    assert np.isfinite(row["diameter"])  # keep the rejected candidate inspectable
    assert not row["converged"] and not row["accepted"]
    assert row["optimizer_message"] == fit["optimizer_message"]


def test_nonfinite_optimizer_output_is_invalid(monkeypatch):
    from scipy.optimize import OptimizeResult

    monkeypatch.setattr("scipy.optimize.minimize", lambda *a, **kw: OptimizeResult(
        x=np.full(9, np.nan), fun=np.nan, success=True, status=0,
        message="reported success", nit=1, nfev=1))
    fit = gf.fit_npc_model(_make_npc(per=4), subunit_init=False)
    assert fit["converged"]
    assert not fit["candidate_valid"] and not fit["ok"]


def test_degenerate_candidate_is_not_scientifically_valid():
    fit = gf.fit_npc_model(np.zeros((20, 3)), subunit_init=False, max_iter=10)
    assert not fit["ok"] and not fit["candidate_valid"]


def test_mixed_average_pools_only_converged_valid_fits(monkeypatch):
    points = _make_npc(per=4, rim=2, tilt_deg=15, seed=5)
    fit = gf.fit_npc_model(points, subunit_init=False, max_iter=6000, max_fev=12000)
    assert fit["ok"]
    fits = iter([fit, {**fit, "ok": False, "converged": False,
                       "optimizer_message": "evaluation limit"}])
    monkeypatch.setattr(gf, "fit_npc_model", lambda *a, **kw: next(fits))
    result = gf.average_npc_geomfit([points, points], min_gof=-100)
    assert result["n_accepted"] == 1
    assert result["particle_transforms"][1] is None
    np.testing.assert_array_equal(result["points"], gf.align_to_canonical(points, fit))


def test_an_excluded_particle_is_fitted_but_neither_accepted_nor_pooled():
    parts = [_make_npc(diameter=100, inter=40, rim=5, tilt_deg=t, seed=40 + i)
             for i, t in enumerate((0.0, 10.0, 5.0))]
    full = gf.average_npc_geomfit(parts, subunit_init=False)
    res = gf.average_npc_geomfit(parts, subunit_init=False, exclude={1: "duplicate of #1"})
    assert [r["qc"] for r in res["table"]] == ["", "duplicate of #1", ""]
    assert full["table"][1]["accepted"] and not res["table"][1]["accepted"]
    assert res["aligned"][1] is not None                       # still inspectable
    assert res["particle_transforms"][1] is None               # never replayed
    assert res["n_accepted"] == full["n_accepted"] - 1
    assert res["points"].shape[0] == full["points"].shape[0] - res["aligned"][1].shape[0]


# --- bounded physical optimizer (no saturating transforms) ---------------------
def _geom(fit):
    return np.array([fit["diameter"], fit["inter"], fit["rim"], fit["tilt_deg"]])


def test_an_active_rim_bound_converges_on_the_bound_within_budget():
    """True corner σ 6 nm under a 10 nm floor: the answer is the floor itself,
    reached and declared converged at the default budget (the logistic transform
    made the floor an asymptote the step test could not reach)."""
    fit = gf.fit_npc_model(_make_npc(diameter=100, inter=50, rim=6, seed=21),
                           subunit_init=False, rim_bounds=(10.0, 30.0))
    assert fit["ok"] and fit["rim"] == 10.0
    assert "rim min" in fit["at_bound"]
    assert fit["nit"] < 1500


def test_an_active_tilt_cap_is_reported_on_the_cap_with_its_penalty_apart():
    fit = gf.fit_npc_model(_make_npc(diameter=100, inter=50, rim=4, tilt_deg=30, az=0.6, seed=22),
                           subunit_init=False, tilt_max_deg=20.0)
    assert fit["ok"] and abs(fit["tilt_deg"] - 20.0) < 0.01
    assert "tilt max" in fit["at_bound"]
    assert 0.0 <= fit["constraint_penalty"] <= 1e-6       # reported apart from the likelihood
    assert np.isfinite(fit["nll"])


def test_widening_inactive_bounds_leaves_the_solution():
    P = _make_npc(diameter=100, inter=50, rim=4, tilt_deg=12, az=-1.0, seed=23)
    a = gf.fit_npc_model(P, subunit_init=False)
    b = gf.fit_npc_model(P, subunit_init=False, diameter_bounds=(40.0, 160.0),
                         inter_bounds=(20.0, 150.0), rim_bounds=(0.5, 40.0))
    assert a["ok"] and b["ok"] and a["at_bound"] == b["at_bound"] == ""
    np.testing.assert_allclose(_geom(a), _geom(b), atol=0.01)


def test_fixed_parameters_stay_exactly_fixed():
    P = _make_npc(diameter=104, inter=50, rim=4, seed=24)
    fit = gf.fit_npc_model(P, subunit_init=False, diameter_bounds=(100.0, 100.0))
    assert fit["diameter"] == 100.0 and "radius" not in fit["simplex_spread"]
    flat = gf.fit_npc_model(P, subunit_init=False, tilt_max_deg=0.0)
    assert flat["tilt_deg"] == 0.0 and "tilt_x" not in flat["simplex_spread"]


def test_fit_is_deterministic():
    P = _make_npc(diameter=100, inter=50, rim=5, tilt_deg=8, seed=25)
    a, b = gf.fit_npc_model(P, subunit_init=False), gf.fit_npc_model(P, subunit_init=False)
    assert a["nll"] == b["nll"] and np.array_equal(_geom(a), _geom(b)) and a["start"] == b["start"]


def test_tighter_tolerances_do_not_move_the_answer(monkeypatch):
    """Convergence is judged by what a tighter test changes physically."""
    P = _make_npc(diameter=100, inter=50, rim=5, tilt_deg=8, az=2.0, seed=26)
    a = gf.fit_npc_model(P, subunit_init=False)
    monkeypatch.setattr(gf, "_XATOL", gf._XATOL / 10)
    monkeypatch.setattr(gf, "_FATOL", gf._FATOL / 10)
    b = gf.fit_npc_model(P, subunit_init=False, max_iter=6000, max_fev=12000)
    assert a["ok"] and b["ok"]
    np.testing.assert_allclose(_geom(a), _geom(b), atol=0.01)
    assert abs(a["nll"] - b["nll"]) < 1e-6
    assert max(a["simplex_spread"].values()) < 0.01         # the final simplex, physically


def test_a_wrong_phase_basin_is_escaped_by_the_half_period_start(monkeypatch):
    """Two phase basins by construction: the upper ring is twisted by half a
    period and carries fewer points, so the lower ring's phase is the global
    optimum and the upper ring's a local one. Started on the upper ring's phase,
    the fit converges -- and would be accepted -- in the wrong basin unless a
    start half a period on is also run. (Idealised untwisted pores tried did not
    produce such a basin: the simplex escaped from half a period off.)"""
    rng = np.random.default_rng(0)
    ang = 0.2 + 2 * np.pi * np.arange(8) / 8
    lower = np.column_stack([50 * np.cos(ang), 50 * np.sin(ang), np.full(8, -25.0)])
    upper = np.column_stack([50 * np.cos(ang + np.pi / 8), 50 * np.sin(ang + np.pi / 8),
                             np.full(8, 25.0)])
    P = np.vstack([rng.normal(c, 2.0, (14, 3)) for c in lower]
                  + [rng.normal(c, 2.0, (8, 3)) for c in upper])
    real_ring, real_starts = gf.fit_double_ring, gf._starts

    def on_the_upper_ring(*args, **kwargs):
        out = dict(real_ring(*args, **kwargs))
        out["phase"] = 0.2 + np.pi / 8
        return out

    def phase_error(fit):
        return (np.degrees(fit["phase"] - 0.2) + 22.5) % 45.0 - 22.5

    monkeypatch.setattr(gf, "fit_double_ring", on_the_upper_ring)
    monkeypatch.setattr(gf, "_starts", lambda *a, **k: [s for s in real_starts(*a, **k)
                                                        if "half period" not in s[0]])
    trapped = gf.fit_npc_model(P, subunit_init=False)
    assert trapped["ok"] and abs(abs(phase_error(trapped)) - 22.5) < 1.0   # the wrong basin
    monkeypatch.setattr(gf, "_starts", real_starts)
    fit = gf.fit_npc_model(P, subunit_init=False)
    assert fit["ok"] and abs(phase_error(fit)) < 1.0
    assert fit["start"] == "ring axis, half period"
    assert (trapped["nll"] - fit["nll"]) * fit["n"] > 100            # far better likelihood


def test_ambiguity_is_reported_among_the_searched_solutions_only():
    from types import SimpleNamespace

    def cand(d, inter, nll, ok=True):
        return dict(finite=True, res=SimpleNamespace(success=ok), nll=nll,
                    m=dict(radius=d / 2.0, inter=inter))

    chosen = cand(100, 60, 5.000)
    near = cand(104, 66, 5.001)                    # same structure (< 10 nm): not an alternative
    alt = cand(100, 85, 5.000 + 1.5 / 30)          # 1.5 nats worse over 30 points
    far = cand(130, 60, 5.000 + 9.0 / 30)
    unconv = cand(70, 60, 4.9, ok=False)           # not converged: never an alternative
    got = gf._ambiguity(chosen, [chosen, near, alt, far, unconv], 30)
    assert got["ambiguous"] and abs(got["alt_dnll"] - 1.5) < 1e-9
    assert got["alt_diameter"] == 100 and got["alt_inter"] == 85
    clear = gf._ambiguity(chosen, [chosen, near, far], 30)
    assert not clear["ambiguous"] and abs(clear["alt_dnll"] - 9.0) < 1e-9
    none = gf._ambiguity(chosen, [chosen, near], 30)        # "not detected", not "unique"
    assert not none["ambiguous"] and np.isnan(none["alt_dnll"])


def test_rows_carry_the_ambiguity_columns():
    row = gf.average_npc_geomfit([_make_npc(seed=28)], subunit_init=False, min_gof=-10)["table"][0]
    for key in ("alt_dnll", "alt_diameter", "alt_inter", "ambiguous"):
        assert key in row


# --- conditional standard errors (observed information) ------------------------
def test_the_curvature_verdict_uses_the_full_inverse_and_refuses_bad_matrices():
    H = np.array([[4.0, 1.9], [1.9, 1.0]])                    # strongly coupled, PD
    cov, reason, cond = gf._curvature_verdict(H)
    np.testing.assert_allclose(cov, np.linalg.inv(H))         # not 1 / diag(H)
    assert reason == "" and cond > 1
    assert not np.allclose(np.diag(cov), 1.0 / np.diag(H))
    for M, word in ((np.array([[1.0, 0.0], [0.0, -1.0]]), "indefinite"),
                    (np.array([[1.0, 0.0], [0.0, 0.0]]), "singular"),
                    (np.diag([1.0, 1e-10]), "ill-conditioned"),
                    (np.array([[np.nan, 0.0], [0.0, 1.0]]), "not finite")):
        cov, reason, _c = gf._curvature_verdict(M)
        assert cov is None and word in reason


def test_conditional_standard_errors_match_the_spread_of_repeated_fits():
    """Calibration: the same pore geometry measured 24 times (different noise);
    the median conditional SE of the diameter and of the inter-ring separation
    is within a factor 1.5 of the spread of the fitted values."""
    fits = [gf.fit_npc_model(_make_npc(diameter=100, inter=50, rim=5, per=8, seed=200 + s),
                             subunit_init=False) for s in range(24)]
    P = [_make_npc(diameter=100, inter=50, rim=5, per=8, seed=200 + s) for s in range(24)]
    se = [gf.conditional_uncertainty(p, f) for p, f in zip(P, fits)]
    assert all(s["available"] for s in se), [s.get("reason") for s in se]
    for key, val in (("se_diameter", "diameter"), ("se_inter", "inter")):
        spread = np.std([f[val] for f in fits], ddof=1)
        ratio = np.median([s[key] for s in se]) / spread
        assert 1 / 1.5 < ratio < 1.5, (key, ratio)
    assert se[0]["label"] == "conditional on this optimum and the model"


def test_conditional_standard_errors_are_refused_when_not_justified():
    on_bound = gf.fit_npc_model(_make_npc(diameter=100, inter=50, rim=6, seed=21),
                                subunit_init=False, rim_bounds=(10.0, 30.0))
    se = gf.conditional_uncertainty(_make_npc(diameter=100, inter=50, rim=6, seed=21), on_bound)
    assert not se["available"] and se["reason"].startswith("active constraint: rim min")
    assert np.isnan(se["se_diameter"])
    assert "ambiguity" in gf.conditional_uncertainty(np.zeros((20, 3)),
                                                     {"ok": True, "ambiguous": True})["reason"]
    assert "not accepted" in gf.conditional_uncertainty(np.zeros((20, 3)), {"ok": False})["reason"]


def test_a_weakly_identified_pore_gets_no_standard_error():
    """Labels at 400 evenly spaced angles on both rings (no corners): the data
    are rotation-invariant, so the in-plane phase is not identified. The fit
    converges, but the information matrix is singular, and no standard error
    is manufactured. (Randomly placed labels still pin the phase: condition ~6,
    a legitimate SE.)"""
    ang = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    P = np.vstack([np.column_stack([50 * np.cos(ang), 50 * np.sin(ang), np.full(400, z)])
                   for z in (-25.0, 25.0)])
    fit = gf.fit_npc_model(P, subunit_init=False, rim_bounds=(1.0, 30.0))
    assert fit["ok"] and fit["at_bound"] == ""
    se = gf.conditional_uncertainty(P, fit)
    assert not se["available"], se
    assert any(s in se["reason"] for s in ("not positive definite", "ill-conditioned")), se
    assert np.isnan(se["se_diameter"])


def test_accepted_rows_carry_the_standard_errors_or_why_not():
    res = gf.average_npc_geomfit([_make_npc(seed=33), _make_npc(rim=6, seed=34)],
                                 subunit_init=False, rim_bounds=(10.0, 30.0), min_gof=-10)
    for row in res["table"]:
        assert {"se_diameter", "se_inter", "se_note"} <= set(row)
    assert any(r["se_note"].startswith("active constraint") for r in res["table"])
