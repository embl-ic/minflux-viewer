"""Sub-pixel / sub-angle refinement of the image registration
(analysis/particle_average.py: _align_one(subpixel=True)): exact re-scoring (the
search's own objective, whatever the blur), never a lower score, the shift window
kept, the limit flag of the returned shift, the objective still monotone."""

from __future__ import annotations

import numpy as np
import pytest

from minflux_viewer.analysis import particle_average as pa
from tests.npc_synthetic import make_set

NPC = {"diameter_nm": 100.0, "corner_nm": 12.0, "symmetry": 8}


def _field_and_template(max_shift=None):
    field = pa._Field(150.0, 3.0, 3.0, max_shift)
    tmpl = pa.geometry_template_image("npc", NPC, 150.0, 3.0, sigma_nm=3.0)
    tf, tn = field.template(tmpl)
    return field, tmpl, tf, tn


def test_the_parabola_finds_the_vertex():
    # samples of -(x - 0.3)^2 at -1, 0, 1
    v = [-(x - 0.3) ** 2 for x in (-1.0, 0.0, 1.0)]
    assert pa._parabola_offset(*v) == pytest.approx(0.3)
    assert pa._parabola_offset(1.0, 0.0, 1.0) == 0.0                 # a minimum, not a peak
    assert pa._parabola_offset(-np.inf, 1.0, 0.5) == 0.0             # a neighbour outside the window
    assert pa._parabola_offset(0.0, 1.0, 0.9) == pytest.approx(0.5 * 0.9 / 1.1)  # vertex 0.409


def test_the_exact_score_is_the_fft_score_at_whole_pixel_lags():
    field, tmpl, tf, tn = _field_and_template()
    rng = np.random.default_rng(2)
    pts = np.column_stack([rng.normal(0, 30, 300), rng.normal(0, 30, 300)])
    pts = pts[np.hypot(pts[:, 0], pts[:, 1]) <= field.reach]
    angles = np.linspace(0, 45, 9, endpoint=False)
    (theta, dx, dy, score), info = pa._align_one(pts, tf, tn, field, angles, want_image=True)
    exact, box, norm = pa._exact_score(pts, theta, dx, dy, tmpl, tn, field)
    assert exact == pytest.approx(score, rel=1e-9)
    assert norm == pytest.approx(info["norm"], rel=1e-12)
    np.testing.assert_allclose(box, info["image"], rtol=0, atol=1e-12)


@pytest.mark.parametrize("seed", range(6))
def test_refinement_never_lowers_the_score_and_reports_the_exact_one(seed):
    field, tmpl, tf, tn = _field_and_template(max_shift=20.0)
    P = make_set(1, seed=seed, occupancy=0.8)[0][0]
    rng = np.random.default_rng(seed)
    pts = pa.transform_points(pa.center_particle(P)[:, :2], rng.uniform(0, 45),
                              rng.uniform(-7, 7), rng.uniform(-7, 7))       # off the grid
    angles = np.linspace(0, 45, 12, endpoint=False)
    grid, _ = pa._align_one(pts, tf, tn, field, angles)
    ref, info = pa._align_one(pts, tf, tn, field, angles, template_img=tmpl, subpixel=True)
    assert ref[3] >= grid[3] - 1e-12
    if info["refined"]:
        assert ref[3] == pytest.approx(pa._exact_score(pts, *ref[:3], tmpl, tn, field)[0], rel=1e-12)
        assert np.hypot(ref[1], ref[2]) <= 20.0 + 1e-9                  # the window holds
    else:
        assert ref == grid


def test_off_is_the_unchanged_grid_search():
    pores = [P for P, _t, _x in make_set(5, seed=8, occupancy=0.8)]
    kw = dict(box_nm=150, pixel_nm=3, n_angles=12, sigma_nm=3, n_workers=1)
    a = pa.average_template_free(pores, n_iter=4, tol=0.0, **kw)
    b = pa.average_template_free(pores, n_iter=4, tol=0.0, subpixel=False, **kw)
    assert a["transforms"] == b["transforms"] and a["score_history"] == b["score_history"]
    assert a["subpixel"] is False


@pytest.mark.parametrize("sigma_nm", [3.0, 30.0])
def test_with_refinement_the_template_free_objective_still_cannot_decrease(sigma_nm):
    pores = [P for P, _t, _x in make_set(8, seed=8, occupancy=0.8)]
    res = pa.average_template_free(pores, n_iter=8, tol=0.0, box_nm=150, pixel_nm=3,
                                   n_angles=12, sigma_nm=sigma_nm, n_workers=1, subpixel=True)
    h = res["score_history"]
    assert res["status"] != pa.STOP_DECREASE
    assert all(b >= a - 1e-12 for a, b in zip(h, h[1:]))
    assert res["subpixel"] is True


# --- a broad blur: the exact score must stay the search's own objective --------
def _broad(max_shift=None):
    field = pa._Field(150.0, 3.0, 30.0, max_shift)                 # blur 10 pixels wide
    tmpl = pa.geometry_template_image("npc", NPC, 150.0, 3.0, sigma_nm=3.0)
    tf, tn = field.template(tmpl)
    return field, tmpl, tf, tn


def test_with_a_broad_blur_the_exact_score_is_the_fft_score_at_every_whole_pixel_lag():
    """Points near the canvas edge leave it when moved, but the search still counts
    their blur inside the box: the direct score must count them too."""
    field, tmpl, tf, tn = _broad()
    rng = np.random.default_rng(16)
    pts = rng.uniform(-140, 140, (300, 2))                         # edge and background points
    inside = pts[np.hypot(pts[:, 0], pts[:, 1]) <= field.reach]
    theta = 20.0
    H = pa._render_canvas(pa.transform_points(inside, theta, 0.0, 0.0), field, [0.0])[0]
    norm = float(np.linalg.norm(H))
    m = field.m
    for kx, ky in ((0, 0), (5, -3), (-m, 0), (m, m), (-m, -m + 1)):
        fft = float(np.sum(tmpl * field.crop(H, kx, ky)) / (norm * tn))
        exact, box, n2 = pa._exact_score(pts, theta, kx * field.px, ky * field.px, tmpl, tn, field)
        assert exact == pytest.approx(fft, rel=1e-9, abs=1e-15), (kx, ky)
        np.testing.assert_allclose(box, field.crop(H, kx, ky), rtol=0, atol=1e-12)
        assert n2 == pytest.approx(norm, rel=1e-12)
    (t, dx, dy, score), info = pa._align_one(pts, tf, tn, field, [theta], want_image=True)
    assert pa._exact_score(pts, t, dx, dy, tmpl, tn, field)[0] == pytest.approx(score, rel=1e-9)
    np.testing.assert_allclose(pa._exact_score(pts, t, dx, dy, tmpl, tn, field)[1], info["image"],
                               rtol=0, atol=1e-12)


@pytest.mark.parametrize("seed", [35, 79, 87, 102, 116, 0, 1, 2])
def test_with_a_broad_blur_refinement_never_lowers_the_grid_score(seed):
    field, tmpl, tf, tn = _broad(max_shift=20.0)
    pts = np.random.default_rng(seed).uniform(-140, 140, (300, 2))
    angles = np.linspace(0, 45, 12, endpoint=False)
    grid, _ = pa._align_one(pts, tf, tn, field, angles)
    ref, info = pa._align_one(pts, tf, tn, field, angles, template_img=tmpl, subpixel=True)
    assert ref[3] >= grid[3]
    if info["refined"]:
        assert ref[3] > grid[3]
        assert ref[3] == pytest.approx(pa._exact_score(pts, *ref[:3], tmpl, tn, field)[0], rel=1e-12)
    else:
        assert ref == grid


# --- the limit flag describes the returned shift ------------------------------
def _moved_out(seed):
    """A pore moved 12-21 nm, mostly along x: refinements can enter the band."""
    rng = np.random.default_rng(seed)
    P = make_set(1, seed=seed, occupancy=0.8)[0][0]
    return pa.transform_points(pa.center_particle(P)[:, :2], rng.uniform(0, 45),
                               rng.uniform(12, 21), rng.uniform(-10, 10))


def _near_the_band(seed):
    """A pore moved 15.5-18.5 nm in any direction, around the band's inner edge (17 nm)."""
    rng = np.random.default_rng(seed)
    P = make_set(1, seed=seed, occupancy=0.8)[0][0]
    length, phi = rng.uniform(15.5, 18.5), rng.uniform(0, 2 * np.pi)
    return pa.transform_points(pa.center_particle(P)[:, :2], rng.uniform(0, 45),
                               length * np.cos(phi), length * np.sin(phi))


@pytest.mark.parametrize("make, seed, grid_at_limit", [
    (_moved_out, 23, False), (_moved_out, 49, False),             # refined into the band
    (_near_the_band, 45, True),                                    # refined out of it
])
def test_the_limit_flag_follows_a_refinement_across_the_band(make, seed, grid_at_limit):
    field, tmpl, tf, tn = _field_and_template(max_shift=20.0)
    angles = np.linspace(0, 45, 36, endpoint=False)
    pts = make(seed)
    grid, g_info = pa._align_one(pts, tf, tn, field, angles)
    ref, info = pa._align_one(pts, tf, tn, field, angles, template_img=tmpl, subpixel=True)
    assert info["refined"] and g_info["at_limit"] == grid_at_limit    # the case crosses the band
    assert info["at_limit"] == (not grid_at_limit)
    assert info["at_limit"] == field.at_limit(ref[1] / field.px, ref[2] / field.px)
    assert info["lag"] == pytest.approx((ref[1] / field.px, ref[2] / field.px))
    assert info["grid_lag"] == g_info["lag"]
    rows = pa.image_particle_table([grid, ref], [pts, pts], [0.0, 0.0], infos=[g_info, info])
    assert [r["at_limit"] for r in rows] == (["yes", ""] if grid_at_limit else ["", "yes"])


@pytest.mark.parametrize("n_angles", [12, 36])
def test_the_limit_flag_is_always_the_returned_shifts(n_angles):
    field, tmpl, tf, tn = _field_and_template(max_shift=20.0)
    angles = np.linspace(0, 45, n_angles, endpoint=False)
    for seed in range(30):
        pts = _moved_out(seed)
        ref, info = pa._align_one(pts, tf, tn, field, angles, template_img=tmpl, subpixel=True)
        assert info["at_limit"] == field.at_limit(ref[1] / field.px, ref[2] / field.px), seed
