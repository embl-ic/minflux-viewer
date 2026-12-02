"""Leave-one-out scores and the score-outlier flag of the image averagers
(analysis/particle_average.py, analysis/particle_quality.py)."""

from __future__ import annotations

import numpy as np
import pytest

from minflux_viewer.analysis import particle_average as pa
from minflux_viewer.analysis import particle_quality as pq
from minflux_viewer.analysis import particle_stats as ps
from tests.npc_synthetic import make_set

KW = dict(box_nm=150, pixel_nm=3, n_angles=12, sigma_nm=3, n_workers=1)


def _stray(seed=5, n=160):
    """A ring of half the pore's radius: clearly unlike the pores. (A diffuse
    cloud is NOT a useful outlier here: its smooth image still correlates well
    with a blurred reference, so its normalised score stays near the pores'.)"""
    rng = np.random.default_rng(seed)
    t = rng.uniform(0, 2 * np.pi, n)
    return np.column_stack([20 * np.cos(t) + rng.normal(0, 3, n),
                            20 * np.sin(t) + rng.normal(0, 3, n), rng.normal(0, 10, n)])


def test_leave_one_out_scores_use_the_consensus_of_the_others():
    rng = np.random.default_rng(0)
    contribs = [rng.random((6, 6)) for _ in range(5)]
    images = [rng.random((6, 6)) for _ in range(5)]
    norms = [2.0, 3.0, 1.5, 4.0, 2.5]
    got = pa.leave_one_out_scores(contribs, images, norms)
    for i in range(5):
        ref = sum(c for j, c in enumerate(contribs) if j != i) / 4
        want = np.sum(ref * images[i]) / (np.linalg.norm(ref) * norms[i])
        assert got[i] == pytest.approx(want, rel=1e-12)
    assert np.isnan(pa.leave_one_out_scores(contribs[:1], images[:1], norms[:1])).all()
    missing = pa.leave_one_out_scores(contribs, [None, *images[1:]], norms)
    assert np.isnan(missing[0]) and np.isfinite(missing[1:]).all()


def test_the_symmetrised_shares_add_up_to_the_symmetrised_reference():
    """With the C8 projection each particle's share is exactly its own term: the
    consensus without particle i equals the reference made from the others."""
    pores = [P for P, _t, _x in make_set(5, seed=8, occupancy=0.8)]
    field = pa._Field(150, 3, 3)
    parts = [pa.center_particle(p) for p in pores]
    rng = np.random.default_rng(1)
    transforms = [(float(rng.uniform(0, 45)), float(rng.normal(0, 2)), float(rng.normal(0, 2)), 0.0)
                  for _ in parts]
    norms = [float(rng.uniform(1, 3)) for _ in parts]
    shares = pa._consensus_contributions(parts, transforms, [{"norm": n} for n in norms], 8, field)
    full = pa._symmetrised_reference(parts, transforms, norms, 8, field, 3)
    np.testing.assert_allclose(sum(shares) / len(parts), full, rtol=0, atol=1e-12)
    others = pa._symmetrised_reference(parts[1:], transforms[1:], norms[1:], 8, field, 3)
    np.testing.assert_allclose((sum(shares) - shares[0]) / (len(parts) - 1), others,
                               rtol=0, atol=1e-12)


def test_the_free_methods_loo_score_is_the_score_against_the_others():
    """At a fixed point the returned reference is the consensus of the scored
    images; each row's LOO score is the score against that consensus without
    the particle's own share -- recomputed here from scratch."""
    pores = [P for P, _t, _x in make_set(8, seed=8, occupancy=0.8)]
    res = pa.average_template_free(pores, n_iter=30, tol=1e-4, **KW)
    assert res["status"] == pa.STOP_FIXED
    field = pa._Field(150, 3, 3)
    parts = pa._prepare_particles(pores, False)[0]
    angles = np.linspace(0.0, 360.0, KW["n_angles"], endpoint=False)
    trans, infos = pa._align_all(parts, res["template"], field=field, angles=angles,
                                 executor=None, want_images=True)
    assert [t[:3] for t in trans] == [t[:3] for t in res["transforms"]]   # the same images
    shares = [inf["image"] / inf["norm"] for inf in infos]
    np.testing.assert_allclose(sum(shares) / len(shares), res["template"], rtol=0, atol=1e-12)
    want = pa.leave_one_out_scores(shares, [inf["image"] for inf in infos],
                                   [inf["norm"] for inf in infos])
    np.testing.assert_allclose([r["loo_score"] for r in res["table"]], want, rtol=1e-12)


@pytest.mark.parametrize("seed", [0, 3, 7])
@pytest.mark.parametrize("method", ["assisted", "template"])
def test_a_particle_unlike_the_others_is_flagged_and_stays_accepted(method, seed):
    """With a stable reference -- the fixed template, or the 8-fold symmetrised
    one -- the planted particle is flagged on every draw and no pore is. (The
    generic template-free method's learned reference is itself unstable on a
    small sparse set: there the flag is unreliable, as its tooltip says.)"""
    pores = [P for P, _t, _x in make_set(9, seed=8, occupancy=0.8)]
    parts = pores + [_stray(seed)]
    if method == "assisted":
        res = pa.average_template_free(parts, n_iter=10, tol=1e-4, reference_symmetry=8,
                                       rotation_period_deg=45.0, **KW)
    else:
        tmpl = pa.geometry_template_image("npc", {"diameter_nm": 100.0, "corner_nm": 12.0,
                                                  "symmetry": 8}, 150, 3.0, sigma_nm=3.0)
        res = pa.average_template_provided(parts, tmpl, rotation_period_deg=45.0, **KW)
        assert [r["loo_score"] for r in res["table"]] == [r["score"] for r in res["table"]]
    rows = res["table"]
    assert rows[-1]["score_outlier"] == "yes" and rows[-1]["accepted"]        # a flag only
    assert "score outlier" in rows[-1]["flags"]
    assert not any(r["score_outlier"] for r in rows[:-1])
    assert res["score_outlier_rule"]["available"] and res["n_accepted"] == len(parts)
    assert ps.run_summary(rows)["counts"]["score_outliers"] == 1


def test_excluded_particles_get_no_loo_score_and_are_never_judged():
    pores = [P for P, _t, _x in make_set(8, seed=8, occupancy=0.8)]
    res = pa.average_template_free(pores + [_stray()], exclude={8: "by hand"}, n_iter=5,
                                   tol=1e-4, **KW)
    assert np.isnan(res["table"][8]["loo_score"]) and res["table"][8]["score_outlier"] == ""
    assert all(np.isfinite(r["loo_score"]) for r in res["table"][:8])


def test_the_outlier_rule_needs_rows_and_spread():
    few = [{"accepted": True, "loo_score": 0.5} for _ in range(4)]
    assert not pq.mark_score_outliers(few)["available"]
    assert all(r["score_outlier"] == "" for r in few)
    flat = [{"accepted": True, "loo_score": 0.5} for _ in range(6)]
    assert "do not vary" in pq.mark_score_outliers(flat)["reason"]
    rows = [{"accepted": True, "loo_score": v} for v in (0.80, 0.82, 0.79, 0.81, 0.83, 0.2)]
    rows.append({"accepted": False, "loo_score": 0.0})
    rule = pq.mark_score_outliers(rows)
    assert [r["score_outlier"] for r in rows] == ["", "", "", "", "", "yes", ""]
    assert rule["threshold"] == pytest.approx(rule["median"] - 3 * rule["mad"])
    assert rule["mad"] == pytest.approx(1.4826 * 0.015)
