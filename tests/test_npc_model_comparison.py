"""Corner occupancy and the AICc model comparison of the 3-D NPC model fit
(analysis/npc_geomfit.py): reported, never deciding acceptance."""

from __future__ import annotations

import numpy as np
import pytest

from minflux_viewer.analysis import npc_geomfit as gf
from minflux_viewer.analysis import particle_stats as ps
from tests.npc_synthetic import make_npc


def test_corner_occupancy_counts_the_labelled_corners():
    P, _t, truth = make_npc(occupancy=0.6, blinks=4, seed=12)
    fit = gf.fit_npc_model(P, subunit_init=False)
    assert fit["ok"]
    occ = gf.corner_occupancy(P, fit)
    occupied = truth["occupied"]                       # 8 lower corners, then 8 upper
    assert occ["corners"] == 16 and occ["occupied"] == int(occupied.sum())
    assert (occ["lower"], occ["upper"]) == (int(occupied[:8].sum()), int(occupied[8:].sum()))


def test_an_invalid_fit_has_no_occupancy():
    occ = gf.corner_occupancy(np.zeros((3, 3)), {"candidate_valid": False})
    assert occ == {"occupied": None, "upper": None, "lower": None, "corners": None}


def test_aicc_is_the_small_sample_akaike_criterion():
    assert gf.aicc({"n_free": 9, "n": 100, "nll": 2.5}) == pytest.approx(
        2 * 9 + 2 * 250.0 + 2 * 9 * 10 / 90)
    assert np.isnan(gf.aicc({"n_free": 9, "n": 10, "nll": 1.0}))       # n - k - 1 <= 0
    assert np.isnan(gf.aicc({"n": 100, "nll": 1.0}))                   # no parameter count


@pytest.mark.parametrize("truth, expected", [
    (dict(separation=50.0), "base"),
    (dict(separation=0.0), "one_ring"),
    (dict(symmetry=7), "fold_minus"),
    (dict(symmetry=9), "fold_plus"),
])
def test_the_comparison_prefers_the_true_model_when_well_sampled(truth, expected):
    P, _t, _x = make_npc(occupancy=1.0, blinks=5, seed=3, **truth)
    fit = gf.fit_npc_model(P, subunit_init=False)        # always two rings, 8-fold
    cmp = gf.compare_models(P, fit, subunit_init=False)
    assert cmp["preferred"] == expected and cmp["decisive"], cmp


def test_decisive_needs_a_lead_of_two(monkeypatch):
    """The rule itself, on stand-in fits with exact likelihoods."""
    n = 200

    def fake(points, **kw):
        one_ring = tuple(kw.get("inter_bounds", ())) == (0.0, 0.0)
        nll = {7: 1.05, 9: 1.05}.get(kw.get("symmetry"), 1.0)
        return {"ok": True, "n": n, "n_free": 8 if one_ring else 9, "nll": nll}

    monkeypatch.setattr(gf, "fit_npc_model", fake)
    base = {"ok": True, "n": n, "n_free": 9, "nll": 1.0, "symmetry": 8}
    cmp = gf.compare_models(np.zeros((n, 3)), base)
    # one ring: same likelihood, one parameter fewer -> AICc lower by 2 + a little
    assert cmp["preferred"] == "one_ring"
    assert cmp["d_aicc"]["one_ring"] == pytest.approx(gf.aicc(fake(None, inter_bounds=(0.0, 0.0)))
                                                      - gf.aicc(base))
    assert cmp["decisive"] is (-cmp["d_aicc"]["one_ring"] >= gf.AICC_DECISIVE)
    close = dict(base, nll=1.0 - 1.2 / n)               # base within 2 of the one-ring model
    assert gf.compare_models(np.zeros((n, 3)), close)["decisive"] is False


def test_the_population_fit_reports_occupancy_and_the_optional_comparison():
    parts = [make_npc(occupancy=0.9, blinks=4, seed=s)[0] for s in (21, 22, 23)]
    off = gf.average_npc_geomfit(parts, subunit_init=False, uncertainty=False)
    assert off["model_comparison"] is None
    assert all(r["model_pref"] == "" and np.isnan(r["d_aicc_one_ring"]) for r in off["table"])
    assert all(isinstance(r["occupied_corners"], int) for r in off["table"])
    on = gf.average_npc_geomfit(parts, subunit_init=False, uncertainty=False, model_comparison=True)
    acc = [r for r in on["table"] if r["accepted"]]
    summary = on["model_comparison"]
    assert acc and summary["compared"] == len(acc)
    assert summary["complete"] + summary["incomplete"] == len(acc)
    assert sum(summary["preferred"].values()) == summary["complete"]
    for key in ("one_ring", "fold_minus", "fold_plus"):
        vals = [r[f"d_aicc_{key}"] for r in acc if np.isfinite(r[f"d_aicc_{key}"])]
        cover = summary["coverage"][key]
        assert (cover["available"], cover["of"]) == (len(vals), len(acc))
        assert cover["favours_base"] + cover["favours_alternative"] + cover["within"] == len(vals)
    assert summary["population_evidence_available"] is False
    assert not any("sum" in key for key in summary)               # no independence-blind aggregate
    assert all(r["model_pref"] for r in acc)
    # a report only: the same acceptance and the same pool
    assert [r["accepted"] for r in on["table"]] == [r["accepted"] for r in off["table"]]
    np.testing.assert_array_equal(on["points"], off["points"])


def test_low_occupancy_is_a_flag_and_changes_no_acceptance():
    P, _t, truth = make_npc(occupancy=0.25, blinks=6, seed=33)
    assert truth["occupied"].sum() < 6                  # below the 6-of-16 threshold
    res = gf.average_npc_geomfit([P], subunit_init=False, uncertainty=False, min_gof=-10.0)
    row, fit = res["table"][0], res["fits"][0]
    assert fit["candidate_valid"]
    assert row["occupied_corners"] < 6 and "low occupancy" in row["flags"]
    assert row["accepted"] == bool(fit["ok"])
    if row["accepted"]:
        assert ps.run_summary(res["table"])["counts"]["low_occupancy"] == 1


# --- an incomplete comparison is never decisive -------------------------------
def _stand_in_fits(fail=None, how="not converged", n=200):
    """Stand-in refits: every alternative loses to the base fit by about 400 AICc,
    except *fail*, which ends as *how*."""
    def fake(points, **kw):
        one_ring = tuple(kw.get("inter_bounds", ())) == (0.0, 0.0)
        key = "one_ring" if one_ring else {7: "fold_minus", 9: "fold_plus"}.get(kw.get("symmetry"))
        if key == fail and how == "no valid fit":
            return {"ok": False, "candidate_valid": False, "optimizer_message": "Too few finite points"}
        if key == fail and how == "not converged":
            return {"ok": False, "candidate_valid": True, "converged": False,
                    "optimizer_message": "Maximum number of iterations has been exceeded."}
        if key == fail and how == "AICc undefined":
            return {"ok": True, "n": n, "n_free": n, "nll": 2.0}      # n - k - 1 <= 0
        return {"ok": True, "n": n, "n_free": 8 if one_ring else 9, "nll": 2.0}
    return fake


_BASE = {"ok": True, "n": 200, "n_free": 9, "nll": 1.0, "symmetry": 8}


def test_the_comparison_statuses_are_named():
    assert (gf.CMP_OK, gf.CMP_NO_FIT, gf.CMP_NOT_CONVERGED, gf.CMP_UNDEFINED) == (
        "ok", "no valid fit", "not converged", "AICc undefined")


def test_a_complete_comparison_with_large_leads_is_decisive(monkeypatch):
    monkeypatch.setattr(gf, "fit_npc_model", _stand_in_fits())
    cmp = gf.compare_models(np.zeros((200, 3)), _BASE)
    assert cmp["complete"] and cmp["unavailable"] == [] and "reason" not in cmp
    assert set(cmp["status"].values()) == {"ok"}
    assert cmp["preferred"] == "base" and cmp["decisive"]


@pytest.mark.parametrize("how", ["no valid fit", "not converged", "AICc undefined"])
@pytest.mark.parametrize("fail", ["one_ring", "fold_plus"])
def test_a_failed_alternative_makes_the_comparison_incomplete_not_decisive(monkeypatch, fail, how):
    monkeypatch.setattr(gf, "fit_npc_model", _stand_in_fits(fail, how))
    cmp = gf.compare_models(np.zeros((200, 3)), _BASE)
    assert not cmp["complete"] and cmp["unavailable"] == [fail]
    assert cmp["decisive"] is False                              # the missing model might have won
    assert cmp["status"][fail] == how
    assert cmp["preferred"] == "base"                            # still reported, among the available
    assert np.isnan(cmp["d_aicc"][fail])
    others = [k for k in cmp["d_aicc"] if k != fail]
    assert all(cmp["d_aicc"][k] > 300 for k in others)           # the finite pairwise values stay
    assert cmp["labels"][fail] in cmp["reason"] and how in cmp["reason"]
    if how == "not converged":
        assert "iterations" in cmp["detail"][fail]


def test_the_summary_counts_crops_and_keeps_incomplete_comparisons_apart(monkeypatch):
    monkeypatch.setattr(gf, "fit_npc_model", _stand_in_fits())
    complete = gf.compare_models(np.zeros((200, 3)), _BASE)
    monkeypatch.setattr(gf, "fit_npc_model", _stand_in_fits("fold_plus"))
    incomplete = gf.compare_models(np.zeros((200, 3)), _BASE)
    s = gf.summarize_comparisons([complete, incomplete])
    assert (s["compared"], s["complete"], s["incomplete"], s["decisive"]) == (2, 1, 1, 1)
    assert s["preferred"] == {"two rings, 8-fold": 1}
    assert s["coverage"]["fold_plus"] == {"label": "two rings, 9-fold", "available": 1, "of": 2,
                                          "unavailable": {"not converged": 1},
                                          "favours_base": 1, "favours_alternative": 0, "within": 0}
    one_ring = s["coverage"]["one_ring"]
    assert (one_ring["available"], one_ring["favours_base"]) == (2, 2)
    assert s["population_evidence_available"] is False and "independent" in s["population_note"]
    assert not any("sum" in key for key in s)


def test_an_alternative_that_does_not_converge_changes_no_acceptance(monkeypatch):
    real = gf.fit_npc_model

    def nine_fold_fails(points, **kw):
        if kw.get("symmetry") == 9:
            return {"ok": False, "candidate_valid": True, "converged": False,
                    "optimizer_message": "Maximum number of iterations has been exceeded."}
        return real(points, **kw)

    parts = [make_npc(occupancy=0.9, blinks=4, seed=s)[0] for s in (21, 22)]
    off = gf.average_npc_geomfit(parts, subunit_init=False, uncertainty=False)
    monkeypatch.setattr(gf, "fit_npc_model", nine_fold_fails)
    on = gf.average_npc_geomfit(parts, subunit_init=False, uncertainty=False, model_comparison=True)
    acc = [r for r in on["table"] if r["accepted"]]
    assert acc and all("(not decisive; incomplete: two rings, 9-fold not converged)"
                       in r["model_pref"] for r in acc)
    assert all(np.isnan(r["d_aicc_fold_plus"]) and np.isfinite(r["d_aicc_one_ring"]) for r in acc)
    summary = on["model_comparison"]
    assert (summary["complete"], summary["decisive"], summary["preferred"]) == (0, 0, {})
    assert summary["coverage"]["fold_plus"]["unavailable"] == {"not converged": len(acc)}
    assert [r["accepted"] for r in on["table"]] == [r["accepted"] for r in off["table"]]
    np.testing.assert_array_equal(on["points"], off["points"])


def test_crops_that_share_observations_add_no_population_evidence():
    """Two crops of one pore that share most of their localizations are two rows,
    not two independent pores: the summary forms no evidence aggregate over them."""
    from minflux_viewer.analysis import particle_overlap as po
    from minflux_viewer.core.particle_set import ParticleData

    P, _t, _x = make_npc(occupancy=1.0, blinks=4, seed=44)
    n = len(P)
    ident = dict(kind="raw-store-sha256-v1", fingerprint="f" * 64, row_view=["last", True], n_rows=n)
    parts = [ParticleData(points=P[rows], tid=rows, source_row=rows, loc=P[rows] * 1e-9,
                          source="synthetic",
                          meta=dict(source_identity=ident, rezero_offset=[0.0, 0.0, 0.0]))
             for rows in (np.arange(n - 4), np.arange(4, n))]
    overlap = po.source_overlap(parts)
    assert overlap["exclude"] == {} and {r.status for r in overlap["rows"]} == {"shared"}
    res = gf.average_npc_geomfit([p.points for p in parts], subunit_init=False, uncertainty=False,
                                 model_comparison=True, exclude=overlap["exclude"])
    for row, o in zip(res["table"], overlap["rows"]):
        row.update(o.as_table())
    accepted = [r for r in res["table"] if r["accepted"]]
    assert len(accepted) == 2 and ps.independence(accepted)["n_units"] == 1
    summary = res["model_comparison"]
    assert summary["compared"] == 2                               # counted as crops ...
    assert summary["population_evidence_available"] is False      # ... never as evidence
    assert not any("sum" in key for key in summary)


# --- occupancy is counted on trace centroids ----------------------------------
def _sites_and_a_spanning_trace():
    """Fourteen corners with four localizations each (two traces of two) and one
    trace whose eight localizations span the other two corners: its centroid
    supports neither. 29 traces, enough for a fit on their centroids."""
    ang = np.arange(8) * np.pi / 4
    ring = np.column_stack([50 * np.cos(ang), 50 * np.sin(ang), np.zeros(8)])
    corners = np.vstack([ring + [0, 0, -25.0], ring + [0, 0, 25.0]])
    rng = np.random.default_rng(77)
    raw = np.repeat(np.vstack([corners[2:], corners[:2]]), 4, axis=0) + rng.normal(0, 1, (64, 3))
    tid = np.r_[np.repeat(np.arange(28), 2), np.full(8, 28)]
    return raw, tid


@pytest.mark.parametrize("grouped", [False, True])
def test_occupancy_counts_trace_centroids_whatever_the_fit_used(grouped):
    from minflux_viewer.analysis.particle_average import collapse_traces

    raw, tid = _sites_and_a_spanning_trace()
    fitted = collapse_traces(raw, tid) if grouped else raw
    res = gf.average_npc_geomfit([fitted], init_particles=[raw], init_tids=[tid],
                                 subunit_init=False, uncertainty=False)
    fit, row = res["fits"][0], res["table"][0]
    assert fit["ok"]
    assert row["occupancy_from"] == gf.OCCUPANCY_TRACES
    assert res["occupancy_from"] == {gf.OCCUPANCY_TRACES: 1}
    centroids = collapse_traces(raw, tid)
    assert row["occupied_corners"] == 14 == gf.corner_occupancy(centroids, fit)["occupied"]
    if not grouped:
        assert gf.corner_occupancy(raw, fit)["occupied"] == 16  # what raw points would claim
    # the fit is the likelihood's on the fitted points; occupancy changes nothing in it
    direct = gf.fit_npc_model(fitted, init_points=raw, init_tid=tid, subunit_init=False)
    assert direct["params"] == fit["params"] and row["accepted"] == bool(direct["ok"])


def test_occupancy_says_what_it_counted_without_usable_trace_ids():
    raw, tid = _sites_and_a_spanning_trace()
    pts, what = gf.occupancy_points(raw, raw, None)
    assert what == gf.OCCUPANCY_NO_TIDS and len(pts) == 64
    assert gf.occupancy_points(raw, raw, tid[:-1])[1] == gf.OCCUPANCY_BAD_TIDS
    assert gf.occupancy_points(raw, None, None)[1] == gf.OCCUPANCY_FITTED
    assert gf.occupancy_points(raw, raw + 1.0, tid)[1] == gf.OCCUPANCY_FITTED   # not the fitted data
    centroids, what = gf.occupancy_points(raw, raw, tid)
    assert what == gf.OCCUPANCY_TRACES and len(centroids) == 29
    res = gf.average_npc_geomfit([raw], init_particles=[raw], init_tids=[None],
                                 subunit_init=False, uncertainty=False)
    assert res["table"][0]["occupancy_from"] == gf.OCCUPANCY_NO_TIDS
    assert res["table"][0]["occupied_corners"] == 16


# --- trace ids that are no identity -------------------------------------------
def _spoiled(tid, which):
    t = np.asarray(tid).astype(float)
    if which == "all_nan":
        t[:] = np.nan
    elif which == "partial_nan":
        t[:4] = np.nan
    elif which == "infinite":
        t[0] = np.inf
    else:                                                    # "none": an object array
        t = t.astype(object)
        t[5] = None
    return t


@pytest.mark.parametrize("which, grouped", [
    ("all_nan", False), ("partial_nan", False), ("infinite", False), ("none", False),
    ("all_nan", True), ("partial_nan", True), ("infinite", True),   # None ids cannot be grouped
])
def test_missing_or_non_finite_trace_ids_are_never_trace_centroids(which, grouped):
    """Grouping would merge them into one fictitious emitter (numpy groups every NaN
    together): the particle is counted on its raw localizations, and says so."""
    from minflux_viewer.analysis.particle_average import collapse_traces

    raw, tid = _sites_and_a_spanning_trace()
    bad = _spoiled(tid, which)
    fitted = collapse_traces(raw, bad) if grouped else raw
    pts, what = gf.occupancy_points(fitted, raw, bad)
    assert what == gf.OCCUPANCY_INVALID_TIDS
    np.testing.assert_array_equal(pts, raw)                  # every localization, as it is


def test_one_finite_id_is_a_genuine_single_trace():
    raw, _tid = _sites_and_a_spanning_trace()
    pts, what = gf.occupancy_points(raw, raw, np.full(len(raw), 7.0))
    assert what == gf.OCCUPANCY_TRACES and pts.shape == (1, 3)
    np.testing.assert_allclose(pts[0], raw.mean(axis=0))


def test_all_nan_ids_give_no_fictitious_low_occupancy():
    raw, tid = _sites_and_a_spanning_trace()
    res = gf.average_npc_geomfit([raw], init_particles=[raw], init_tids=[_spoiled(tid, "all_nan")],
                                 subunit_init=False, uncertainty=False)
    row, fit = res["table"][0], res["fits"][0]
    assert fit["ok"] and row["accepted"]
    assert row["occupancy_from"] == gf.OCCUPANCY_INVALID_TIDS
    assert res["occupancy_from"] == {gf.OCCUPANCY_INVALID_TIDS: 1}
    assert row["occupied_corners"] == 16 == gf.corner_occupancy(raw, fit)["occupied"]
    assert "low occupancy" not in str(row.get("flags") or "")


def test_partial_ids_survive_a_particle_set_round_trip_and_are_labelled(tmp_path):
    from minflux_viewer.core.particle_set import ParticleData, load_particle_set, save_particle_set

    raw, tid = _sites_and_a_spanning_trace()
    path = tmp_path / "partial.h5"
    save_particle_set(path, [ParticleData(points=raw, tid=_spoiled(tid, "partial_nan")),
                             ParticleData(points=raw + 500.0, tid=None)])
    partial, absent = load_particle_set(path)
    assert partial.tid is not None and int(np.isnan(partial.tid).sum()) == 4
    assert absent.tid is None                                # an absent column loads as None
    res = gf.average_npc_geomfit([partial.points, absent.points],
                                 init_particles=[partial.points, absent.points],
                                 init_tids=[partial.tid, absent.tid],
                                 subunit_init=False, uncertainty=False)
    assert [r["occupancy_from"] for r in res["table"]] == [gf.OCCUPANCY_INVALID_TIDS,
                                                           gf.OCCUPANCY_NO_TIDS]
