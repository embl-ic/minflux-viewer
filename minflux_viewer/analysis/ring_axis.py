"""
minflux_viewer.analysis.ring_axis
=================================
**Axis and midplane of a double-ring particle** (a nuclear pore complex): the
orientation step that whole-cloud PCA cannot do.

Why not PCA
-----------
For two uniformly labelled rings of radius ``R`` a distance ``d`` apart, the
covariance is ``diag(R²/2, R²/2, d²/4)``. Once ``d > √2·R`` (≈ 71 nm for a
100 nm pore) the smallest-variance direction lies *in* the ring plane, and near
that ratio it is close to arbitrary. An NPC measured with an uncorrected axial
scale crosses that line easily, so a plane-normal (PCA) estimate turns the pore
on its side.

What is fitted instead
----------------------
The double-circle model of Sau et al. (Nature 2025): two parallel circles of
common radius on a shared axis. Here the axis is **searched** rather than fixed
to +Z. For a candidate axis ``n`` the points are projected onto the plane
perpendicular to ``n`` and fitted with one circle (centre, ``R``). Along ``n``
they are fitted with two parallel planes ``cz ± h/2``. Each point costs its
radial plus axial absolute deviation, **truncated at** ``cap_nm``, so isolated
background localizations count as a constant and cannot steer the axis. The
axis is searched on a grid over the tilt cap (tilt ≤ ``tilt_max_deg``) and then
refined on finer grids. The search is deterministic and has no
optimizer start to get wrong.

The **midplane** is halfway between the two fitted planes, not the point
centroid. A ring with more labelled sites therefore does not pull it, and the
lateral centre is the circle centre, not the centroid of the occupied corners.
A single ring is the special case ``h ≈ 0``.

Pure NumPy, Qt-free. Distances in nm.
"""

from __future__ import annotations

import numpy as np

from .geometry import rotation_a_to_b

DEFAULT_TILT_MAX_DEG = 45.0
#: Truncation of the per-point (radial + axial) absolute deviation, nm. A point
#: farther than this from the double-ring surface costs the same wherever it is.
DEFAULT_CAP_NM = 30.0
#: Fewest points for which an axis is estimated at all.
MIN_POINTS = 8

#: Axis search: a coarse grid over the tilt cap, then each of the best
#: ``_N_SEEDS`` well-separated cells refined on 5×5 grids of these spacings
#: (each level spans ±2 steps, more than the previous level's spacing).
_COARSE_STEP_DEG = 5.0
_REFINE_STEPS_DEG = (2.0, 0.6, 0.2)
_N_SEEDS = 2
_INNER_ITERS = 4


def tilt_vector_normal(tx_deg: float, ty_deg: float) -> np.ndarray:
    """Unit axis for a tilt vector: tilt ``hypot(tx, ty)`` degrees from +Z
    toward azimuth ``atan2(ty, tx)``. Smooth through zero tilt, unlike
    (tilt, azimuth), where the azimuth is undefined at zero tilt."""
    t = np.deg2rad(float(np.hypot(tx_deg, ty_deg)))
    az = float(np.arctan2(ty_deg, tx_deg))
    return np.array([np.sin(t) * np.cos(az), np.sin(t) * np.sin(az), np.cos(t)])


def _frame(normal) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """In-plane axes ``u, v`` and the axis ``n``. The frame is the one used by
    :func:`rotation_a_to_b` ``(normal → +Z)``, so the in-plane angles measured here
    are the angles a particle has after that untilt."""
    R = rotation_a_to_b([0.0, 0.0, 1.0], normal)
    return R[:, 0], R[:, 1], R[:, 2]


def _kasa_centre(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Algebraic (Kåsa) least-squares circle centre."""
    A = np.column_stack([a, b, np.ones_like(a)])
    sol, *_ = np.linalg.lstsq(A, -(a * a + b * b), rcond=None)
    return float(-0.5 * sol[0]), float(-0.5 * sol[1])


def _two_level(z_sorted: np.ndarray, h_min: float = 0.0) -> tuple[float, float]:
    """Exact 1-D two-medians of sorted values → ``(lower, upper)`` level.

    Two levels ``cz ± h/2`` minimising ``Σ ||z − cz| − h/2|`` are the medians of
    the two contiguous groups that split the sorted values best. Every split is
    scored from prefix sums. Levels closer than ``h_min`` are moved apart
    symmetrically to ``h_min`` (a double ring was asserted)."""
    z = z_sorted
    n = z.size
    if n < 2:
        v = float(z[0]) if n else 0.0
        return v - 0.5 * h_min, v + 0.5 * h_min
    S = np.concatenate([[0.0], np.cumsum(z)])
    k = np.arange(1, n)                           # left z[:k], right z[k:]
    ml = (k - 1) // 2
    cost_l = z[ml] * (ml + 1) - S[ml + 1] + (S[k] - S[ml + 1]) - z[ml] * (k - ml - 1)
    mr = k + (n - k - 1) // 2
    cost_r = (z[mr] * (mr - k + 1) - (S[mr + 1] - S[k])
              + (S[n] - S[mr + 1]) - z[mr] * (n - mr - 1))
    j = int(np.argmin(cost_l + cost_r))
    lo, hi = float(z[ml[j]]), float(z[mr[j]])
    if hi - lo < h_min:
        mid = 0.5 * (lo + hi)
        lo, hi = mid - 0.5 * h_min, mid + 0.5 * h_min
    return lo, hi


def _fit_on_axis(P0: np.ndarray, normal: np.ndarray, cap: float,
                 h_min: float = 0.0) -> dict | None:
    """Circle + two planes for one axis, on centred points ``P0``. Inliers are
    re-selected a few times (truncated cost), starting from an axial window
    around the median so far background cannot capture a plane."""
    u, v, n = _frame(normal)
    a, b, z = P0 @ u, P0 @ v, P0 @ n
    zm = float(np.median(z))
    mad = float(np.median(np.abs(z - zm)))
    inl = np.abs(z - zm) <= 3.0 * mad + 2.0 * cap
    e = None
    cx = cy = R = cz = h = 0.0
    for _ in range(_INNER_ITERS):
        if int(inl.sum()) < MIN_POINTS:
            return None
        cx, cy = _kasa_centre(a[inl], b[inl])
        r = np.hypot(a - cx, b - cy)
        R = float(np.median(r[inl]))
        lo, hi = _two_level(np.sort(z[inl]), h_min)
        cz, h = 0.5 * (lo + hi), hi - lo
        e_rad = np.abs(r - R)
        e_ax = np.abs(np.abs(z - cz) - 0.5 * h)
        e = e_rad + e_ax
        new = e < cap
        if np.array_equal(new, inl):
            break
        inl = new
    if e is None:
        return None
    return dict(cx=cx, cy=cy, cz=cz, radius=R, inter=h,
                cost=float(np.mean(np.minimum(e, cap))), inliers=inl,
                a=a, b=b, z=z, u=u, v=v, n=n, e_rad=e_rad, e_ax=e_ax)


def _search_axis(P0: np.ndarray, tilt_max: float, cap: float, h_min: float) -> np.ndarray:
    """Tilt vector (degrees) of the lowest-cost axis inside the tilt cap: coarse
    grid, the best few well-separated cells, each refined on finer grids."""
    def _cost(P0, t, cap) -> float:
        f = _fit_on_axis(P0, tilt_vector_normal(*t), cap, h_min)
        return np.inf if f is None else f["cost"]

    T = float(tilt_max)
    g = np.arange(-T, T + 1e-9, _COARSE_STEP_DEG)
    cells: list[tuple[float, float]] = [(float(x), float(y)) for x in g for y in g
                                        if np.hypot(x, y) <= T + 1e-9]
    if not any(abs(x) < 1e-9 and abs(y) < 1e-9 for x, y in cells):
        cells.append((0.0, 0.0))
    costs = np.array([_cost(P0, cell, cap) for cell in cells])
    order = np.argsort(costs, kind="stable")
    seeds: list[np.ndarray] = []
    for i in order:
        if not np.isfinite(costs[i]):
            break
        cell = np.asarray(cells[i], float)
        if all(np.hypot(*(cell - s)) >= 3.0 * _COARSE_STEP_DEG for s in seeds):
            seeds.append(cell)
        if len(seeds) >= _N_SEEDS:
            break
    if not seeds:
        return np.zeros(2)
    best_t: np.ndarray = seeds[0]
    best_c = float("inf")
    offs = [np.array([dx, dy], float) for dx in range(-2, 3) for dy in range(-2, 3)
            if dx or dy]
    for seed in seeds:
        t: np.ndarray = seed
        c = _cost(P0, seed, cap)
        for step in _REFINE_STEPS_DEG:
            centre = t                                # the whole grid around one centre
            for off in offs:
                cand = centre + step * off
                if np.hypot(*cand) > T + 1e-9:
                    continue
                cc = _cost(P0, cand, cap)
                if cc < c:
                    t, c = cand, cc
        if c < best_c:
            best_t, best_c = t, c
    return np.asarray(best_t, float)


def fit_double_ring(points, *, tilt_max_deg: float = DEFAULT_TILT_MAX_DEG,
                    axis=None, inter_min_nm: float = 0.0, cap_nm: float = DEFAULT_CAP_NM,
                    symmetry: int = 8) -> dict:
    """Axis, midplane centre, radius and plane separation of a double ring.

    ``axis`` fixes the axis (e.g. ``(0, 0, 1)``) instead of searching the tilt
    cap. ``inter_min_nm`` asserts two rings at least that far apart. Without it
    a tilted *single* ring is an admissible answer, and with only a few labelled
    corners it can fit about as well as two flat rings whose corners are split
    between them. Returns ``ok`` plus ``normal`` (unit, ``z ≥ 0``), ``tilt_deg``,
    ``azimuth``, ``center`` (circle centre on the midplane, world nm),
    ``radius``, ``inter`` (plane separation), ``phase`` (``symmetry``-fold
    angular phase in the untilted frame, rad, from the first circular harmonic
    of the inliers' angles), ``rim`` (radial scatter σ from the mean absolute
    radial deviation), ``cost`` (mean truncated deviation, nm),
    ``n``/``n_inliers``. ``ok`` is False when there are fewer than
    :data:`MIN_POINTS` finite points or the fit is degenerate; the numbers are
    still returned when they could be computed."""
    P = np.asarray(points, float)
    if P.ndim != 2 or P.shape[1] < 3:
        return dict(ok=False, reason="needs (N, 3) points", n=0)
    P = P[np.all(np.isfinite(P[:, :3]), axis=1), :3]
    n_pts = int(P.shape[0])
    if n_pts < MIN_POINTS:
        return dict(ok=False, reason="too few points", n=n_pts)
    origin = np.median(P, axis=0)
    P0 = P - origin
    cap = float(cap_nm)
    h_min = max(float(inter_min_nm), 0.0)
    if axis is not None:
        normal = np.asarray(axis, float).ravel()[:3]
        normal = normal / (np.linalg.norm(normal) or 1.0)
    else:
        normal = tilt_vector_normal(*_search_axis(P0, max(float(tilt_max_deg), 0.0), cap, h_min))
    if normal[2] < 0:
        normal = -normal
    f = _fit_on_axis(P0, normal, cap, h_min)
    if f is None:
        return dict(ok=False, reason="too few inliers", n=n_pts, normal=normal)
    inl = f["inliers"]
    center = origin + f["cx"] * f["u"] + f["cy"] * f["v"] + f["cz"] * f["n"]
    theta = np.arctan2(f["b"][inl] - f["cy"], f["a"][inl] - f["cx"])
    m = max(int(symmetry), 1)
    phase = float(np.angle(np.mean(np.exp(1j * m * theta))) / m) if theta.size else 0.0
    rim = float(np.sqrt(np.pi / 2.0) * np.mean(f["e_rad"][inl])) if inl.any() else float("nan")
    tilt = float(np.degrees(np.arccos(np.clip(normal[2], -1.0, 1.0))))
    ok = bool(np.all(np.isfinite(center)) and np.isfinite(f["radius"]) and f["radius"] > 1e-6
              and np.isfinite(f["inter"]))
    return dict(ok=ok, normal=normal, tilt_deg=tilt,
                azimuth=float(np.arctan2(normal[1], normal[0])), center=center,
                radius=float(f["radius"]), inter=float(f["inter"]), phase=phase, rim=rim,
                cost=f["cost"], n=n_pts, n_inliers=int(inl.sum()), symmetry=m)


def untilt_matrix(fit: dict) -> np.ndarray:
    """4×4 rigid transform taking a particle into its ring frame: axis → +Z about
    the fitted centre, with the centre (ring centre on the midplane) at the origin."""
    R = np.asarray(rotation_a_to_b(fit["normal"], [0.0, 0.0, 1.0]), float)
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = -R @ np.asarray(fit["center"], float)
    return M
