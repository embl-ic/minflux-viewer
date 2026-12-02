"""Population statistics of a particle-average run (analysis/particle_stats.py):
run summary, group bootstrap, mode sensitivity, split halves."""

from __future__ import annotations

import numpy as np

from minflux_viewer.analysis import particle_stats as ps


def _rows(n_groups=10, per_group=2, seed=0, ambiguous=()):
    """Rows as the overlap check leaves them for one acquisition whose crops
    were all comparable by source row: every comparison decided."""
    rng = np.random.default_rng(seed)
    rows, k = [], 1
    for g in range(1, n_groups + 1):
        d, i = rng.normal(100, 4), rng.normal(60, 5)
        for _ in range(per_group):
            rows.append({"particle": k, "accepted": True, "group": g, "diameter": d,
                         "inter": i, "ambiguous": "yes" if k in ambiguous else "",
                         "alt_diameter": d + 20.0, "alt_inter": i - 15.0,
                         "overlap_sig": 0, "overlap_unresolved": []})
            k += 1
    return rows


def test_run_summary_counts_what_the_table_shows():
    rows = [{"accepted": True, "at_bound": "rim min", "overlap": "shared", "score_outlier": "yes"},
            {"accepted": True, "ambiguous": "yes", "at_limit": "yes", "overlap": "none"},
            {"accepted": False, "qc": "compact: ring radius 7.2 nm", "overlap": "unknown",
             "score_outlier": "yes"},
            {"accepted": False, "qc": "", "overlap": "duplicate"}]
    s = ps.run_summary(rows)
    assert s["counts"] == {"input": 4, "accepted": 2, "kept_out_by_checks": 1, "at_bound": 1,
                           "ambiguous": 1, "at_shift_limit": 1, "sharing_observations": 2,
                           "overlap_unknown": 1, "z_scaling_unset": 0, "at_box_edge": 0,
                           "score_outliers": 1,          # among the accepted rows only
                           "low_occupancy": 0}
    assert s["text"].startswith("2 accepted / 4 input") and "1 kept out by the checks" in s["text"]
    assert "1 score outlier(s)" in s["text"]


def test_the_bootstrap_resamples_whole_groups_and_is_seeded():
    # every group holds two identical, group-unique values: a draw that split a
    # group would contain some value an odd number of times
    rows = _rows(12, per_group=2)
    vals = np.array([r["diameter"] for r in rows])
    groups = np.array([r["group"] for r in rows])
    seen = []

    def stat(x):
        _u, c = np.unique(x, return_counts=True)
        seen.append(bool(np.all(c % 2 == 0)))
        return float(np.median(x))

    a = ps.group_bootstrap(vals, groups, n_boot=300, seed=3, stat=stat)
    assert all(seen) and len(seen) == 301           # the estimate + 300 draws
    b = ps.group_bootstrap(vals, groups, n_boot=300, seed=3)
    assert a["available"] and a["ci"] == b["ci"]
    assert a["n_crops"] == 24 and a["n_groups"] == 12 and a["ci"][0] < a["estimate"] < a["ci"][1]


def test_too_few_groups_give_no_interval_rather_than_a_narrow_one():
    rows = _rows(4, per_group=6)                    # 24 crops, but only 4 independent groups
    vals = np.array([r["diameter"] for r in rows])
    out = ps.group_bootstrap(vals, np.array([r["group"] for r in rows]))
    assert not out["available"] and out["ci"] is None and "4 independent" in out["reason"]
    const = ps.group_bootstrap(np.full(20, 100.0), np.arange(20))
    assert not const["available"] and "did not vary" in const["reason"]


def test_population_summary_reports_mode_sensitivity_and_its_estimand():
    rows = _rows(10, per_group=1, ambiguous={2, 5})
    s = ps.population_summary(rows, n_boot=200)
    d = s["diameter"]
    vals = np.array([r["diameter"] for r in rows])
    amb = np.array([bool(r["ambiguous"]) for r in rows])
    assert d["estimate"] == np.median(vals) and d["n_ambiguous"] == 2
    assert d["median_without_ambiguous"] == np.median(vals[~amb])
    assert d["median_with_alternatives"] == np.median(np.where(amb, vals + 20.0, vals))
    assert "selected crop fits" in s["estimand"] and "not model or selection bias" in s["estimand"]
    text = ps.describe_population(s)
    assert "median diameter" in text and "2 ambiguous" in text
    few = ps.describe_population(ps.population_summary(_rows(3), n_boot=50))
    assert "interval unavailable" in few


def test_split_halves_keep_groups_together_and_refuse_too_few():
    rows = _rows(10, per_group=3) + [{"particle": 99, "accepted": False, "group": 1}]
    h = ps.split_halves(rows, seed=1)
    assert h["available"] and h["n_groups"] == 10
    ga = {rows[i]["group"] for i in h["a"]}
    gb = {rows[i]["group"] for i in h["b"]}
    assert not ga & gb and len(ga) == len(gb) == 5
    assert sorted(h["a"] + h["b"]) == list(range(30))        # every accepted crop once
    assert ps.split_halves(rows, seed=1) == h                 # seeded
    small = ps.split_halves(_rows(5, per_group=4))
    assert not small["available"] and small["a"] == [] and "5 independent" in small["reason"]


def test_decided_comparisons_establish_independence_of_the_overlap_groups():
    s = ps.population_summary(_rows(10, per_group=2), n_boot=200)
    assert s["overlap_known"] is True and s["n_groups"] == s["n_overlap_groups"] == 10
    assert s["diameter"]["available"] and "note" not in s["independence"]


def test_a_group_number_alone_does_not_establish_independence():
    rows = _rows(12, per_group=1)
    for r in rows:
        del r["overlap_sig"], r["overlap_unresolved"]
    s = ps.population_summary(rows, n_boot=200)
    assert s["overlap_known"] is False
    for key in ("diameter", "inter"):
        assert not s[key]["available"] and s[key]["ci"] is None
        assert "no overlap comparison evidence" in s[key]["reason"]
        assert s[key]["estimate"] == np.median([r[key] for r in rows])  # still descriptive
    assert "no overlap comparison evidence" in ps.describe_population(s)
    h = ps.split_halves(rows)
    assert not h["available"] and h["a"] == h["b"] == []
    assert "no overlap comparison evidence" in h["reason"]


def _crop(rows_idx, ident, shift=0.0, seed=0):
    from minflux_viewer.core.particle_set import ParticleData

    rng = np.random.default_rng(seed)
    pts = rng.normal(0, 20, (rows_idx.size, 3)) + shift
    return ParticleData(points=pts, tid=rows_idx.astype(float), source="acq",
                        source_row=rows_idx, meta={"source_identity": dict(ident),
                                                   "rezero_offset": [0.0, 0.0, 0.0]})


def _with_overlap(parts):
    from minflux_viewer.analysis import particle_overlap as po

    report = po.source_overlap(parts)
    rows = [dict(particle=i + 1, accepted=True, diameter=100.0 + i, inter=50.0 + (i % 7),
                 **r.as_table()) for i, r in enumerate(report["rows"])]
    return report, rows


def test_mixed_legacy_representations_never_give_independent_groups():
    """The cross-check's case: eight crops, each present twice -- raw positions
    kept, or display positions and re-zero offset only -- with no identity."""
    from minflux_viewer.core.particle_set import ParticleData

    rng = np.random.default_rng(0)
    parts = []
    for i in range(8):
        pts = rng.normal(size=(20, 3))
        off = np.array([i * 1000.0, i * 1000.0, 0.0])
        common = dict(tid=np.arange(20), source="same acquisition",
                      meta={"rezero_offset": off.tolist()})
        parts += [ParticleData(points=pts.copy(), loc=(pts + off) * 1e-9, **common),
                  ParticleData(points=pts.copy(), **common)]
    report, rows = _with_overlap(parts)
    assert {r.status for r in report["rows"]} == {"unknown"} and report["n_groups"] == 16
    s = ps.population_summary(rows, n_boot=200)
    assert s["overlap_known"] is False and s["n_groups"] == 1
    assert not s["diameter"]["available"] and not s["inter"]["available"]
    assert "could not be decided" in s["independence"]["note"]
    h = ps.split_halves(rows)
    assert not h["available"] and h["a"] == h["b"] == []
    assert "could not be decided" in h["reason"]


def test_one_acquisition_under_two_fingerprints_is_drawn_together():
    """Same Imspector dataset id, different data: the comparisons are
    undecidable, so its crops form one independent group -- including two
    crops whose status is the stronger 'shared'."""
    did = "6f1c2d4e-0000-4000-8000-00000000abcd"
    x1 = {"fingerprint": "F1", "row_view": ["last", True], "n_rows": 1000, "msr_dataset_did": did}
    x2 = {**x1, "fingerprint": "F2"}
    parts = [_crop(np.arange(0, 20), x1, seed=1), _crop(np.arange(10, 30), x1, seed=2),
             _crop(np.arange(100, 120), x1, seed=3), _crop(np.arange(200, 220), x2, 5.0, 4),
             _crop(np.arange(300, 320), x2, 5.0, 5)]
    only_x, rows_x = _with_overlap(parts)
    assert [r.status for r in only_x["rows"]] == ["shared", "shared", "unknown", "unknown",
                                                  "unknown"]
    assert rows_x[0]["overlap_unresolved"]           # kept behind the stronger status
    s = ps.population_summary(rows_x, n_boot=200)
    assert s["overlap_known"] is False and s["n_groups"] == 1 and not s["diameter"]["available"]
    assert not ps.split_halves(rows_x)["available"]
    # Beside nine acquisitions that are decided: the five crops of X stay together.
    others = []
    for a in range(9):
        ident = {"fingerprint": f"A{a}", "row_view": ["last", True], "n_rows": 1000,
                 "msr_dataset_did": f"6f1c2d4e-0000-4000-8000-0000000000{a:02d}"}
        others += [_crop(np.arange(0, 20), ident, seed=10 + 2 * a),
                   _crop(np.arange(50, 70), ident, seed=11 + 2 * a)]
    _rep, rows = _with_overlap(parts + others)
    s = ps.population_summary(rows, n_boot=200)
    assert s["overlap_known"] is False and s["n_overlap_groups"] == 22 and s["n_groups"] == 19
    assert s["diameter"]["available"] and "could not be decided" in ps.describe_population(s)
    h = ps.split_halves(rows, seed=0)
    assert h["available"] and h["n_groups"] == 19
    x_in = [set(range(5)) & set(h["a"]), set(range(5)) & set(h["b"])]
    assert sorted(len(x) for x in x_in) == [0, 5]     # never split across the halves


def test_registering_one_half_onto_the_other_and_their_agreement():
    rng = np.random.default_rng(4)
    L = np.concatenate([np.column_stack([np.linspace(-40, 40, 60), np.zeros(60)]),
                        np.column_stack([np.full(30, -40.0), np.linspace(0, 40, 30)])])
    A = np.repeat(L, 6, axis=0) + rng.normal(0, 2, (540, 2))
    B = np.repeat(L, 6, axis=0) + rng.normal(0, 2, (540, 2))
    th = np.deg2rad(70.0)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    B = (R @ B.T).T + (12.0, -9.0)
    A3, B3 = np.column_stack([A, np.zeros(540)]), np.column_stack([B, np.zeros(540)])
    kw = dict(box_nm=200, pixel_nm=4, sigma_nm=4)
    before = ps.image_agreement(A3, B3, **kw)
    ref, moved, reg = ps.register_onto(A3, B3, n_angles=72, **kw)
    after = ps.image_agreement(ref, moved, **kw)
    assert after > 0.8 > before
