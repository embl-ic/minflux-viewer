"""Image registration of the particle averagers (analysis/particle_average.py):
finite-field correlation, one pixel grid, the NPC phase search, the shift
window, and the NPC-mode quality check."""

from __future__ import annotations

import numpy as np
import pytest

from minflux_viewer.analysis import particle_average as pa
from tests.npc_synthetic import make_npc, make_set


def _cluster(x, y, n=200, seed=0, sigma=2.0):
    rng = np.random.default_rng(seed)
    return np.column_stack([rng.normal(x, sigma, n), rng.normal(y, sigma, n)])


def _l_shape(seed=0):
    rng = np.random.default_rng(seed)
    p = np.concatenate([np.column_stack([np.linspace(-40, 40, 60), np.zeros(60)]),
                        np.column_stack([np.full(30, -40.0), np.linspace(0, 40, 30)])])
    p = np.repeat(p, 8, axis=0) + rng.normal(0, 2.0, (p.shape[0] * 8, 2))
    return p - p.mean(axis=0)


def test_the_fft_score_is_exactly_the_overlap_of_the_moved_particle():
    """At every searched lag the FFT value equals the template's overlap with the
    particle's canvas image moved by that lag -- the motion then applied."""
    rng = np.random.default_rng(31)
    field = pa._Field(60.0, 3.0, 3.0)
    tmpl = rng.random((field.n, field.n))
    tf, _tn = field.template(tmpl)
    pts = rng.normal(0, 25, (300, 2))
    H = pa._render_canvas(pts, field, [0.0, 33.0])
    cc = pa._correlate(H, tf, field)
    checked = 0
    for kx in range(-field.m, field.m + 1):
        for ky in range(-field.m, field.m + 1):
            for a in range(2):
                direct = float(np.sum(tmpl * field.crop(H[a], kx, ky)))
                got = cc[a, kx % field.fft, ky % field.fft]
                assert abs(got - direct) < 1e-9 * max(1.0, abs(direct))
                checked += 1
    assert checked == 2 * (2 * field.m + 1) ** 2
    assert np.all(np.isneginf(cc[:, ~field.allowed]))


def test_a_wrapped_match_is_not_rewarded():
    """Template blobs 90 nm apart, particle blobs 30 nm apart, box 120 nm: since
    90 ≡ -30 (mod 120), moving the particle by +60 nm matches *both* blobs if the
    image wraps -- the circular correlation's best score, ~1. The finite field
    scores what that move really overlaps (one blob, the other left the box),
    and its reported score is exactly the overlap of the moved particle."""
    box, px, s = 120.0, 3.0, 3.0
    tmpl = pa.render_points(np.vstack([_cluster(45, 0), _cluster(-45, 0, seed=3)]), box, px,
                            sigma_nm=s)
    particle = np.vstack([_cluster(-15, 0, seed=1), _cluster(15, 0, seed=2)])
    # the former circular correlation on the unpadded box
    src = pa.render_points(particle, box, px, sigma_nm=s)
    cc = np.fft.irfft2(np.fft.rfft2(tmpl) * np.conj(np.fft.rfft2(src)), s=tmpl.shape)
    circular = cc.max() / (np.linalg.norm(src) * np.linalg.norm(tmpl))
    assert circular > 0.9                                   # the wrap scored as a full match
    th, dx, dy, score = pa.align_particle(particle, tmpl, box_nm=box, pixel_nm=px,
                                          angles=[0.0], sigma_nm=s)
    assert score < 0.6                                      # one blob at most, not two
    moved = pa.render_points(particle + (dx, dy), box, px, sigma_nm=s)
    assert np.sum(moved * tmpl) / np.linalg.norm(src) / np.linalg.norm(tmpl) == pytest.approx(
        score, rel=0.05)                                    # scored = what the move does


def test_a_known_shift_near_the_box_edge_is_recovered():
    P = _l_shape()
    tmpl = pa.render_points(P, 200, 4, sigma_nm=4)
    for shift in ((-55.0, 30.0), (48.0, -52.0)):
        _th, dx, dy, _s = pa.align_particle(P + shift, tmpl, box_nm=200, pixel_nm=4,
                                            angles=[0.0], sigma_nm=4)
        assert abs(dx + shift[0]) < 4.0 and abs(dy + shift[1]) < 4.0


def test_one_grid_reports_shifts_in_its_own_pixels():
    n, px = pa.image_grid(151.0, 3.0)
    assert n == 50 and px == pytest.approx(3.02)
    tmpl = pa.render_points(_cluster(0, 0), 151.0, 3.0, sigma_nm=3)
    _th, dx, _dy, _s = pa.align_particle(_cluster(-5 * px, 0, seed=2), tmpl, box_nm=151.0,
                                         pixel_nm=3.0, angles=[0.0], sigma_nm=3)
    assert dx == pytest.approx(15.1)                   # 5 pixels of 3.02 nm, not of 3.0
    img = pa.geometry_template_image("ring", {"diameter_nm": 100, "rim_nm": 10}, 151.0, 3.0)
    assert img.shape == (n, n)


def test_the_npc_template_is_searched_over_one_symmetry_period():
    assert pa.template_rotation_period("npc", {"symmetry": 8}) == 45.0
    assert pa.template_rotation_period("ring", {}) == 360.0
    pores = make_set(12, seed=5, occupancy=1.0, linkage=1.0, jitter_xy=2.0, separation=0.0)
    parts = [P for P, _t, _x in pores]
    truth = [t["phase"] for *_x, t in pores]
    tmpl = pa.geometry_template_image("npc", {"diameter_nm": 100.0, "corner_nm": 8.0,
                                              "symmetry": 8}, 150, 2.0, sigma_nm=2.0)

    def phase_errors(period):
        res = pa.average_template_provided(parts, tmpl, box_nm=150, pixel_nm=2.0, n_angles=36,
                                           sigma_nm=2.0, rotation_period_deg=period,
                                           n_workers=1)
        # rotating by theta takes the particle's corner phase to phase + theta ≡ 0 (mod 45°)
        return np.abs([(np.degrees(ph) + t[0] + 22.5) % 45.0 - 22.5
                       for ph, t in zip(truth, res["transforms"])])

    full, one = phase_errors(360.0), phase_errors(45.0)
    assert np.median(one) < np.median(full)           # 1.25° steps instead of 10°
    assert np.max(one) < 2.0


def test_the_shift_window_limits_and_flags():
    P = _l_shape()
    tmpl = pa.render_points(P, 200, 4, sigma_nm=4)
    field = pa._Field(200, 4, 4, max_shift_nm=20.0)
    tf, tn = field.template(tmpl)
    (_a, dx0, dy0, _s0), info0 = pa._align_one(P + (10.0, 0.0), tf, tn, field, [0.0])
    assert abs(dx0 + 10.0) < 4.0 and abs(dy0) < 4.0 and not info0["at_limit"]
    (_b, dx1, dy1, _s1), info1 = pa._align_one(P + (0.0, 30.0), tf, tn, field, [0.0])
    assert np.hypot(dx1, dy1) <= 20.0 + 1e-9 and info1["at_limit"]
    # without the window the 30 nm is recovered
    free = pa._Field(200, 4, 4)
    tf2, tn2 = free.template(tmpl)
    (_c, _dx2, dy2, _s2), info2 = pa._align_one(P + (0.0, 30.0), tf2, tn2, free, [0.0])
    assert abs(dy2 + 30.0) < 4.0 and not info2["at_limit"]
    # the averagers record the window and report the shift and the flag per row
    parts = [np.column_stack([P, np.zeros(len(P))])]
    res = pa.average_template_provided(parts, tmpl, box_nm=200, pixel_nm=4, n_angles=1,
                                       sigma_nm=4, max_shift_nm=20.0, n_workers=1)
    assert res["max_shift_nm"] == 20.0
    assert {"shift_nm", "at_limit", "ring_radius", "ring_sep", "flags"} <= set(res["table"][0])


def _blob_only(n_traces=40, seed=9):
    B = make_npc(seed=seed, occupancy=0.0, blob=dict(n_traces=n_traces, sigma=4.0))[0]
    return B[np.hypot(B[:, 0], B[:, 1]) < 20]          # drop the one forced corner


def test_npc_mode_excludes_non_pores_and_failed_axes_with_reasons():
    pores = [make_npc(seed=s, occupancy=0.9)[0] for s in range(4)]
    parts = pores + [_blob_only(), pores[0][:6]]        # a compact blob; < 8 points
    tmpl = pa.geometry_template_image("npc", {"diameter_nm": 100.0, "corner_nm": 12.0,
                                              "symmetry": 8}, 150, 3.0, sigma_nm=3.0)
    ring = {"tilt_max_deg": 30.0, "inter_min_nm": 30.0}
    res = pa.average_template_provided(parts, tmpl, n_angles=12, correct_tilt=True,
                                       tilt_axis="ring", ring_options=ring, n_workers=1,
                                       rotation_period_deg=45.0)
    rows = res["table"]
    assert [r["accepted"] for r in rows] == [True] * 4 + [False, False]
    assert rows[4]["qc"].startswith("compact: ring radius") and rows[4]["ring_radius"] < 20
    assert rows[5]["qc"].startswith("ring axis not found") and "sparse" in rows[5]["flags"]
    assert res["particle_transforms"][4] is None and res["candidate_transforms"][4] is not None
    assert res["n_accepted"] == 4
    # generic mode: no NPC criteria at all
    generic = pa.average_template_provided(parts, tmpl, n_angles=12, n_workers=1)
    assert all(r["accepted"] for r in generic["table"])
    assert all(r["qc"] == "" for r in generic["table"])


def test_a_particle_with_no_usable_point_cannot_be_accepted():
    P = _l_shape()
    tmpl = pa.render_points(P, 200, 4, sigma_nm=4)
    parts = [np.column_stack([P, np.zeros(len(P))]), np.full((3, 3), np.nan)]
    res = pa.average_template_provided(parts, tmpl, box_nm=200, pixel_nm=4, n_angles=4,
                                       sigma_nm=4, n_workers=1)
    assert res["table"][1]["qc"] == "no usable points"
    assert res["table"][1]["candidate_valid"] is False and not res["table"][1]["accepted"]
    assert res["candidate_transforms"][1] is None and res["particle_transforms"][1] is None


_RING = {"tilt_max_deg": 30.0, "inter_min_nm": 30.0}


def _unusable():
    """Empty, non-finite, and finite but entirely outside the alignment field
    (box 150 nm, 3 nm pixels: the field reaches 150 nm from the centre)."""
    t = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    far = np.column_stack([300 * np.cos(t), 300 * np.sin(t), np.zeros(t.size)])
    return [np.empty((0, 3)), np.full((5, 3), np.nan), far]


@pytest.mark.parametrize("method", ["template", "free", "assisted"])
def test_an_unusable_particle_never_enters_any_method(method):
    pores = [P for P, _t, _x in make_set(6, seed=8, occupancy=0.8)]
    kw = dict(box_nm=150, pixel_nm=3, n_angles=12, sigma_nm=3, n_workers=1)
    if method == "assisted":
        kw.update(correct_tilt=True, tilt_axis="ring", ring_options=_RING,
                  reference_symmetry=8, rotation_period_deg=45.0)
    tmpl = pa.geometry_template_image("npc", {"diameter_nm": 100.0, "corner_nm": 12.0,
                                              "symmetry": 8}, 150, 3.0, sigma_nm=3.0)

    def run(parts):
        if method == "template":
            return pa.average_template_provided(parts, tmpl, **kw)
        return pa.average_template_free(parts, n_iter=3, tol=0.0, **kw)

    base = run(pores)
    res = run(pores + _unusable())
    rows = res["table"]
    assert len(rows) == res["n_particles"] == 9 and res["n_accepted"] == base["n_accepted"] == 6
    for i in (6, 7, 8):
        assert not rows[i]["accepted"] and rows[i]["qc"].startswith("no usable points")
        assert rows[i]["candidate_valid"] is False and rows[i]["aligned"] is False
        assert np.isnan(rows[i]["angle"]) and np.isnan(rows[i]["score"])
        assert res["particle_transforms"][i] is None and res["candidate_transforms"][i] is None
    assert "alignment field" in rows[8]["qc"]
    # No contribution to the reference, the score, the normalisation or the output.
    np.testing.assert_array_equal(res["points"], base["points"])
    np.testing.assert_array_equal(res["average_image"], base["average_image"])
    if method != "template":
        np.testing.assert_array_equal(res["template"], base["template"])
        assert res["score_history"] == base["score_history"]
    # Table, counts, pooled points and the replay onto another channel agree.
    acc = [i for i, r in enumerate(rows) if r["accepted"]]
    assert len(acc) == res["n_accepted"]
    assert res["points"].shape[0] == sum(rows[i]["n_locs"] for i in acc)
    replay = pa.pool_transformed(pores + _unusable(), res["particle_transforms"])
    np.testing.assert_allclose(replay, res["points"][:, :3], atol=1e-6)


def test_with_no_particle_left_every_row_keeps_its_reason_and_slot():
    from minflux_viewer.analysis import particle_stats as ps

    kw = dict(box_nm=150, pixel_nm=3, n_angles=12, sigma_nm=3, n_workers=1)
    ring = dict(correct_tilt=True, tilt_axis="ring", ring_options=_RING)
    res = pa.average_template_free([_blob_only(), _blob_only(seed=10), np.full((3, 3), np.nan)],
                                   **kw, **ring)
    rows = res["table"]
    assert res["status"] == pa.STOP_NONE_LEFT and not res["converged"]
    assert res["n_particles"] == 3 and res["n_accepted"] == 0 and res["points"].shape == (0, 3)
    for key in ("transforms", "particle_transforms", "candidate_transforms"):
        assert len(res[key]) == 3
    assert res["scores"].shape == (3,) and np.all(np.isnan(res["scores"]))
    assert all(m is None for m in res["candidate_transforms"] + res["particle_transforms"])
    assert rows[0]["qc"].startswith("compact") and rows[1]["qc"].startswith("compact")
    assert rows[2]["qc"] == "no usable points" and rows[2]["candidate_valid"] is False
    assert "candidate_valid" not in rows[0]               # may be accepted by hand for a re-run
    assert all(r["aligned"] is False and np.isnan(r["angle"]) for r in rows)
    assert ps.run_summary(rows)["counts"]["input"] == 3
    assert ps.run_summary(rows)["counts"]["kept_out_by_checks"] == 3
    # every particle kept out by the caller
    pores = [P for P, _t, _x in make_set(3, seed=8, occupancy=0.8)]
    out = pa.average_template_free(pores, exclude={0: "a", 1: "b", 2: "c"}, **kw)
    assert out["status"] == pa.STOP_NONE_LEFT
    assert [r["qc"] for r in out["table"]] == ["a", "b", "c"]
    # an empty input is not a run with nothing accepted
    empty = pa.average_template_free([], **kw)
    assert empty["status"] == pa.STOP_NO_INPUT and empty["table"] == []
    assert empty["n_particles"] == 0 and empty["candidate_transforms"] == []


def test_a_hand_verdict_waives_the_npc_check_but_not_a_missing_point():
    pores = [P for P, _t, _x in make_set(4, seed=8, occupancy=0.8)]
    parts = pores + [_blob_only(), np.full((3, 3), np.nan)]
    kw = dict(box_nm=150, pixel_nm=3, n_angles=12, sigma_nm=3, n_workers=1,
              correct_tilt=True, tilt_axis="ring", ring_options=_RING, override_qc={4, 5})
    tmpl = pa.geometry_template_image("npc", {"diameter_nm": 100.0, "corner_nm": 12.0,
                                              "symmetry": 8}, 150, 3.0, sigma_nm=3.0)
    for res in (pa.average_template_free(parts, n_iter=2, tol=0.0, **kw),
                pa.average_template_provided(parts, tmpl, **kw)):
        rows = res["table"]
        assert rows[4]["accepted"] and rows[4]["qc"] == ""
        assert "NPC check waived by verdict (compact" in rows[4]["flags"]
        assert res["particle_transforms"][4] is not None
        assert not rows[5]["accepted"] and rows[5]["qc"] == "no usable points"
        assert res["n_accepted"] == 5


def test_an_npc_qc_exclusion_never_trains_the_learned_reference():
    pores = [P for P, _t, _x in make_set(6, seed=8, occupancy=0.8)]
    blob = _blob_only(n_traces=200)
    assert blob.shape[0] > max(p.shape[0] for p in pores)       # it would be the seed
    kw = dict(box_nm=150, pixel_nm=3, n_angles=12, n_iter=3, tol=0.0, sigma_nm=3,
              correct_tilt=True, tilt_axis="ring",
              ring_options={"tilt_max_deg": 30.0, "inter_min_nm": 30.0}, n_workers=1)
    base = pa.average_template_free(pores, **kw)
    withx = pa.average_template_free(pores + [blob], **kw)
    assert withx["table"][6]["qc"].startswith("compact")
    np.testing.assert_allclose(withx["template"], base["template"], rtol=0, atol=1e-12)
    np.testing.assert_allclose([t[:3] for t in withx["transforms"][:6]],
                               [t[:3] for t in base["transforms"]], atol=1e-12)
    assert withx["score_history"] == base["score_history"]


def test_progress_counts_the_ring_preparation():
    """The ring preparation (~0.1 s a particle) moves the bar before alignment
    starts; the fraction never goes back; the last call is complete."""
    pores = [P for P, _t, _x in make_set(5, seed=8, occupancy=0.8)]
    kw = dict(box_nm=150, pixel_nm=3, n_angles=8, sigma_nm=3, n_workers=1, correct_tilt=True,
              tilt_axis="ring", ring_options=_RING)
    tmpl = pa.geometry_template_image("npc", {"diameter_nm": 100.0, "corner_nm": 12.0,
                                              "symmetry": 8}, 150, 3.0, sigma_nm=3.0)
    for run, first_total in (
            (lambda cb: pa.average_template_free(pores, n_iter=2, tol=0.0, progress=cb, **kw),
             5 + 2 * 5),
            (lambda cb: pa.average_template_provided(pores, tmpl, progress=cb, **kw), 5 + 5)):
        calls = []
        run(lambda d, t: calls.append((d, t)))
        assert calls[:5] == [(i, first_total) for i in range(1, 6)]    # the preparation first
        assert calls[-1][0] == calls[-1][1]
        fractions = [d / t for d, t in calls]
        assert all(b >= a for a, b in zip(fractions, fractions[1:]))
