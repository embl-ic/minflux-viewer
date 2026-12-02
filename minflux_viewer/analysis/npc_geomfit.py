"""
minflux_viewer.analysis.npc_geomfit
====================================
**Canonical NPC geometry fit**: a parametric, model-based particle averager.

Where the Wanlu two-ring method (:mod:`minflux_viewer.analysis.npc_wanlu`)
requires pre-detected **sub-units** (trace clustering), assigns them to rings by
a **Z-peak KDE**, and imposes the 8-fold by a **separate phase-alignment
heuristic**, this fits a **parametric canonical NPC directly to each particle's
3-D points**, with no sub-unit detection or ring pre-assignment and every
parameter fitted jointly. It yields a per-particle parameter table (diameter,
inter-ring, rim, tilt, …) for studying how a parameter varies across conditions.
It is **not** free of bias. The model (equal corner weights, one isotropic width,
common radius and phase, fixed background fraction) and the particle selection
shape the result, and a local optimizer depends on where it starts.

Model
-----
A canonical NPC = **two rings of ``symmetry`` (=8) Gaussian corners**. In the
canonical frame the corners sit at radius ``R = diameter/2``, evenly spaced in
angle (common in-plane phase ``φ``), on two planes ``z = ±inter/2``
(``inter = 0`` → a single ring). The whole scaffold is tilted (axis tilt +
azimuth) and centred. Each localization is modelled as a draw from the
equal-weight Gaussian mixture of the ``2·symmetry`` corners (width = ``rim``)
plus a uniform background, so the fit is a **maximum-likelihood** estimate over

    R (via diameter), inter, rim, tilt, azimuth, phase, centre(x, y, z).

Fitting is bounded Nelder-Mead on the negative mean log-likelihood, in the
**physical parameters** (each divided by a fixed scale) with explicit bounds; the
tilt is a 2-vector, so zero tilt is an ordinary interior point, and the tilt cap
is a disk (projection plus a penalty, reported separately from the likelihood).
It runs from **several starts**, and the best likelihood wins:

* the **double-ring axis** of :func:`ring_axis.fit_double_ring`, searched over the
  tilt cap, with its midplane centre, radius, separation and 8-fold phase;
* the same fit with the axis **fixed to +Z** (the flat pore of a nuclear envelope
  lying on the coverslip), unless the first start is already there;
* each of these also half a symmetry period on (a sparse pore's corners fit
  two phase basins).

A converged optimum more than 10 nm away in diameter or inter-ring and within
2 nats of the reported one is reported as an ambiguity among the searched
solutions (a warning, never a rejection).

Whole-cloud PCA is not used. For two rings ``d > √2·R`` apart its
smallest-variance axis lies in the ring plane, so it turned pores on their side.
Pure NumPy/SciPy, Qt-free, unit-tested. Distances are in nm.
"""

from __future__ import annotations

import numpy as np

from .geometry import rotation_a_to_b
from .particle_quality import add_box_flag
from .ring_axis import fit_double_ring

DEFAULT_DIAMETER_BOUNDS = (60.0, 130.0)
#: Inter-ring separation, nm, at the data's axial scale. The minimum asserts two
#: rings (0 also admits a single, possibly tilted ring, which sparse labelling can
#: fit about as well as a flat double ring). The maximum leaves room for an
#: uncorrected axial scale; a fit pinned at either bound is flagged.
DEFAULT_INTER_BOUNDS = (30.0, 120.0)
DEFAULT_RIM_BOUNDS = (1.0, 30.0)
DEFAULT_TILT_MAX_DEG = 45.0
DEFAULT_SYMMETRY = 8


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #


def npc_corner_centers(radius: float, inter: float, phase: float,
                       symmetry: int = DEFAULT_SYMMETRY) -> np.ndarray:
    """Canonical corner centres ``(2·symmetry, 3)`` (or ``(symmetry, 3)`` when
    ``inter≈0``): ``symmetry`` corners at *radius* and phase *phase*, on planes
    ``z = ±inter/2``."""
    ang = float(phase) + 2.0 * np.pi * np.arange(int(symmetry)) / int(symmetry)
    ring = np.column_stack([radius * np.cos(ang), radius * np.sin(ang), np.zeros(int(symmetry))])
    if inter <= 1e-6:
        return ring
    lower = ring.copy(); lower[:, 2] = -0.5 * inter
    upper = ring.copy(); upper[:, 2] = +0.5 * inter
    return np.vstack([lower, upper])


def canonical_overlay(radius: float, inter: float, symmetry: int = DEFAULT_SYMMETRY,
                      n: int = 73):
    """Overlay geometry for the inspector → ``(corner_points, [ring_polyline, …])``
    in the canonical frame (nm): the ``2·symmetry`` corner markers + one/two ring
    circles."""
    phi = np.linspace(0.0, 2.0 * np.pi, n)
    z_levels = [0.0] if inter <= 1e-6 else [-0.5 * inter, 0.5 * inter]
    curves = [np.column_stack([radius * np.cos(phi), radius * np.sin(phi), np.full(n, z)])
              for z in z_levels]
    corners = npc_corner_centers(radius, inter, 0.0, symmetry)
    return corners, curves


# --------------------------------------------------------------------------- #
# Physical parameters with explicit bounds
# --------------------------------------------------------------------------- #
# The optimizer works on the physical parameters, each divided by a fixed scale
# (its initial-simplex step), with box bounds. Parameter order: radius,
# inter-ring, rim (nm), the tilt 2-vector (deg; |t| is the tilt, its direction
# the azimuth, so a flat pore is an ordinary interior point), the in-plane
# phase (rad, unbounded: the model is periodic in it) and the centre shift (nm,
# relative to the start's centre). The earlier logistic/tanh transforms made a
# bound an asymptote: near it the optimizer moved far in its own coordinates
# for no physical change, and its step test could not be met within budget.

#: Convergence of the Nelder-Mead simplex, in scaled units: radius 0.00045 nm,
#: inter-ring 0.0015 nm, rim 0.0003 nm, tilt 0.00075 deg, phase 1.5e-5 rad,
#: shift 0.00045 nm. Below the old logistic test's loosest (mid-range) value
#: for every parameter, at the default bounds and at e.g. 90-130 nm diameter,
#: 10-90 nm inter-ring, 10-30 nm rim, 25 deg tilt (that test was stricter
#: towards a bound -- the stall). ``_FATOL`` is in mean negative log-likelihood.
_XATOL = 1.5e-4
_FATOL = 1e-6
_PARAM_NAMES = ("radius", "inter", "rim", "tilt_x", "tilt_y", "phase", "shift_x", "shift_y",
                "shift_z")
#: Outside the tilt cap the likelihood is evaluated at the projection onto the
#: cap; this quadratic penalty (mean nats per squared scaled unit) is then the
#: only change along a ray, so the simplex is pushed back onto the cap.
_TILT_PENALTY = 1.0


def _scales(opt) -> np.ndarray:
    """Scale of each parameter (its unit step in the optimizer's coordinates)."""
    period = 2.0 * np.pi / int(opt["symmetry"])
    return np.array([_STEP_R, _STEP_INTER, _STEP_RIM, _STEP_TILT, _STEP_TILT,
                     _STEP_PHASE * period, _STEP_SHIFT, _STEP_SHIFT, _STEP_SHIFT], dtype=float)


def _bounds(opt) -> list:
    """Physical (lo, hi) per parameter; None = unbounded."""
    T, s = float(opt["tilt_max_deg"]), float(opt["max_shift"])
    return [tuple(opt["r_bounds"]), tuple(opt["d_bounds"]), tuple(opt["s_bounds"]),
            (-T, T), (-T, T), (None, None), (-s, s), (-s, s), (-s, s)]


def _project_tilt(tx: float, ty: float, tilt_max: float) -> tuple[float, float, float]:
    """The tilt vector on the cap's disk, and how far outside it was (deg)."""
    if tilt_max <= 0:
        return 0.0, 0.0, float(np.hypot(tx, ty))
    t = float(np.hypot(tx, ty))
    if t > tilt_max:
        return tx * tilt_max / t, ty * tilt_max / t, t - tilt_max
    return float(tx), float(ty), 0.0


def _penalty(p, opt) -> float:
    _tx, _ty, over = _project_tilt(float(p[3]), float(p[4]), float(opt["tilt_max_deg"]))
    return float(_TILT_PENALTY * (over / _STEP_TILT) ** 2)


def _decode(p, centroid, opt) -> dict:
    """Model geometry from physical parameters (tilt projected onto the cap)."""
    R, inter, rim, tx, ty, phase, sx, sy, sz = (float(v) for v in p)
    tx, ty, _over = _project_tilt(tx, ty, float(opt["tilt_max_deg"]))
    tilt = float(np.hypot(tx, ty))
    az = float(np.arctan2(ty, tx)) if tilt > 0 else 0.0
    tr = np.deg2rad(tilt)
    normal = np.array([np.sin(tr) * np.cos(az), np.sin(tr) * np.sin(az), np.cos(tr)])
    return dict(radius=R, inter=inter, rim=rim, tilt_deg=tilt, azimuth=az, phase=phase,
                normal=normal, center=np.asarray(centroid, float) + np.array([sx, sy, sz]))


def _model_world(m: dict, symmetry: int) -> np.ndarray:
    C = npc_corner_centers(m["radius"], m["inter"], m["phase"], symmetry)
    Rot = rotation_a_to_b([0.0, 0.0, 1.0], m["normal"])
    return (Rot @ C.T).T + m["center"]


def _neg_log_likelihood(p, points, centroid, opt) -> float:
    """Mean negative log-likelihood at the physical parameters *p* (the
    scientific objective: no constraint penalty).

    The log-sum-exp over corners is written out in NumPy (max-shifted): the
    same value as ``scipy.special.logsumexp`` to ~1e-16, about 1.5x faster per
    evaluation on particle-sized arrays, which matters inside the optimizer."""
    m = _decode(p, centroid, opt)
    corners = _model_world(m, opt["symmetry"])
    sig2 = max(m["rim"], 1e-3) ** 2
    d2 = ((points[:, None, :] - corners[None, :, :]) ** 2).sum(axis=-1)   # (N, K)
    log_norm = -1.5 * np.log(2.0 * np.pi * sig2)
    lc = -d2 / (2.0 * sig2)
    mx = lc.max(axis=1)
    log_mean = (mx + np.log(np.exp(lc - mx[:, None]).sum(axis=1))
                + log_norm - np.log(corners.shape[0]))
    b = opt["background"]
    log_signal = np.log(max(1.0 - b, 1e-12)) + log_mean
    log_bg = np.log(b * opt["bg_density"] + 1e-300)
    log_mix = np.logaddexp(log_signal, log_bg)
    val = float(-np.mean(log_mix))
    return val if np.isfinite(val) else 1e18


def _subunit_centers(points, tid):
    """LoG sub-unit centres for initialisation — reuses the Wanlu sub-unit
    clustering (density + Laplacian-of-Gaussian blob gate + single-linkage). The
    sub-units are the NPC corners/labelled sites, so their radius / n-fold phase /
    Z-separation give a robust fit seed. Returns ``(M, 3)`` or ``None``."""
    if tid is None:
        return None
    try:
        from .npc_wanlu import estimate_trace_size, locate_unit_clusters
    except ImportError:
        return None
    P = np.asarray(points, float)
    if P.ndim != 2 or P.shape[1] < 3:
        return None
    t = np.asarray(tid).ravel()
    if t.size != P.shape[0] or np.unique(t).size < 3:
        return None
    try:
        d_unit = 2.0 * float(estimate_trace_size(P[:, :3], t))
        centers, _ = locate_unit_clusters(P[:, :3], t, d_unit)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        return None
    centers = np.asarray(centers, float)
    return centers if (centers.ndim == 2 and centers.shape[0] >= 3) else None


#: Two starts whose axes are closer than this are the same start.
_SAME_START_DEG = 2.0
#: A converged candidate stands for the best one found when its total
#: log-likelihood is within this many nats of it (a likelihood ratio of e^0.5 is
#: no evidence for either); otherwise the better, unconverged one decides ``ok``.
_SAME_OPTIMUM_NATS = 0.5
#: Physical size of the initial Nelder-Mead simplex: radius, inter-ring, rim,
#: tilt-vector component (deg), phase (fraction of one symmetry period), shift.
_STEP_R, _STEP_INTER, _STEP_RIM, _STEP_TILT, _STEP_PHASE, _STEP_SHIFT = (
    3.0, 10.0, 2.0, 5.0, 0.125, 3.0)


def _moment_start(P: np.ndarray) -> dict:
    """Last-resort start (degenerate point sets): +Z axis on the centroid."""
    c = P.mean(axis=0)
    pc = P - c
    return dict(normal=np.array([0.0, 0.0, 1.0]), center=c,
                radius=float(np.median(np.hypot(pc[:, 0], pc[:, 1]))),
                inter=float(2.0 * np.std(pc[:, 2])), rim=5.0, phase=0.0)


def _start_values(ring: dict, units, opt) -> dict:
    """Physical start values from one double-ring estimate, the LoG sub-unit
    centres (if any) overriding radius / phase / inter-ring in that start's frame."""
    sym = int(opt["symmetry"])
    lo_r, hi_r = opt["r_bounds"]
    lo_d, hi_d = opt["d_bounds"]
    lo_s, hi_s = opt["s_bounds"]

    def fin(v, default):
        v = float(v) if v is not None else float("nan")
        return v if np.isfinite(v) else default

    R0 = float(np.clip(fin(ring.get("radius"), lo_r), lo_r, hi_r))
    d0 = float(np.clip(fin(ring.get("inter"), lo_d), lo_d, hi_d))
    s0 = float(np.clip(fin(ring.get("rim"), 5.0), lo_s, hi_s))
    phi0 = fin(ring.get("phase"), 0.0)
    normal = np.asarray(ring["normal"], float)
    center = np.asarray(ring["center"], float)
    if units is not None:
        uflat = (rotation_a_to_b(normal, [0.0, 0.0, 1.0]) @ (units - center).T).T
        r_u = np.hypot(uflat[:, 0], uflat[:, 1])
        if r_u.size >= 3 and np.median(r_u) > 0:
            R0 = float(np.clip(np.median(r_u), lo_r, hi_r))
            th_u = np.arctan2(uflat[:, 1], uflat[:, 0])
            phi0 = float(np.angle(np.mean(np.exp(1j * sym * th_u))) / sym)
            zc = uflat[:, 2]                        # the start's origin is the midplane
            if np.any(zc >= 0) and np.any(zc < 0):
                d0 = float(np.clip(float(np.mean(zc[zc >= 0]) - np.mean(zc[zc < 0])),
                                   lo_d, hi_d))
    tilt = float(np.degrees(np.arccos(np.clip(normal[2], -1.0, 1.0))))
    az = float(np.arctan2(normal[1], normal[0]))
    tilt = min(tilt, 0.99 * opt["tilt_max_deg"]) if opt["tilt_max_deg"] > 0 else 0.0
    return dict(R=R0, inter=d0, rim=s0, tx=tilt * np.cos(az), ty=tilt * np.sin(az),
                phase=phi0, shift=np.zeros(3), center=center)


def _vector(v: dict) -> np.ndarray:
    """Physical parameter vector of a start (shift relative to its centre)."""
    return np.array([v["R"], v["inter"], v["rim"], v["tx"], v["ty"], v["phase"],
                     *np.asarray(v["shift"], float)], dtype=float)


def _free_mask(opt) -> np.ndarray:
    """Parameters the optimizer may move: tilt is fixed at zero when the cap is
    zero, and any parameter whose bounds coincide is fixed at that value."""
    free = np.ones(9, dtype=bool)
    if float(opt["tilt_max_deg"]) <= 0:
        free[3:5] = False
    for i, (lo, hi) in enumerate(_bounds(opt)):
        if lo is not None and hi is not None and hi <= lo:
            free[i] = False
    return free


def _initial_simplex(v: dict, opt, free: np.ndarray) -> np.ndarray:
    """Nelder-Mead start simplex with a physically meaningful step per parameter,
    in scaled units (one vertex per free parameter, stepping inward from a bound).

    SciPy's default perturbs each coordinate by 5 % of its value (0.00025 when it
    is zero), which confined the search to the start's immediate surroundings."""
    def inward(val, step, lo, hi):
        step = min(step, 0.25 * (hi - lo)) if hi > lo else 0.0
        return val + step if val + step <= hi - 1e-6 else val - step

    T = float(opt["tilt_max_deg"])
    t_step = min(_STEP_TILT, 0.25 * T) if T > 0 else 0.0
    edits = [
        ("R", inward(v["R"], _STEP_R, *opt["r_bounds"])),
        ("inter", inward(v["inter"], _STEP_INTER, *opt["d_bounds"])),
        ("rim", inward(v["rim"], _STEP_RIM, *opt["s_bounds"])),
        ("tx", v["tx"] + t_step if np.hypot(v["tx"] + t_step, v["ty"]) < 0.99 * T else v["tx"] - t_step),
        ("ty", v["ty"] + t_step if np.hypot(v["tx"], v["ty"] + t_step) < 0.99 * T else v["ty"] - t_step),
        ("phase", v["phase"] + _STEP_PHASE * 2.0 * np.pi / int(opt["symmetry"])),
    ]
    verts = [_vector(v)]
    for key, val in edits:
        verts.append(_vector({**v, key: val}))
    s = min(_STEP_SHIFT, 0.5 * opt["max_shift"])
    for k in range(3):
        sh = np.zeros(3)
        sh[k] = s
        verts.append(_vector({**v, "shift": sh}))
    sim = np.asarray(verts) / _scales(opt)
    keep = [0] + [i + 1 for i in range(9) if free[i]]     # one vertex per free parameter
    return sim[keep][:, free]


def _objective(uf, p_full, free, scale, points, opt) -> float:
    """What the optimizer minimises: the mean negative log-likelihood plus the
    tilt-cap penalty, at scaled free parameters *uf*."""
    p = p_full.copy()
    p[free] = uf * scale[free]
    return _neg_log_likelihood(p, points, np.zeros(3), opt) + _penalty(p, opt)


#: Two starts closer than this (radius / inter / rim nm, tilt deg, phase as a
#: fraction of a period, shift nm) are run once.
_SAME_START = np.array([1.0, 3.0, 1.0, 1.0, 1.0, 0.02, 1.0, 1.0, 1.0])


def _starts(P, units, opt, h_min) -> list:
    """Start points: each axis (the searched double ring, and +Z unless the ring
    axis is within :data:`_SAME_START_DEG` of it) with its start values (the
    LoG sub-units override radius, phase and separation when available), each
    at its phase and half a symmetry period on (the two basins a sparse pore's
    corners can be assigned to); near-identical starts are dropped.

    Extra starts from the ring estimate's own values (when LoG seeds exist)
    were measured on real data on 27 November 2026: they changed no accepted
    fit and no optimum by 0.01 mean nats but doubled the run time, so they are
    not used."""
    T = float(opt["tilt_max_deg"])
    sym = int(opt["symmetry"])
    axes: list[tuple[str, dict]] = []
    if T > 0:
        searched = fit_double_ring(P, tilt_max_deg=T, inter_min_nm=h_min, symmetry=sym)
        if searched.get("ok"):
            axes.append(("ring axis", searched))
    flat = fit_double_ring(P, axis=(0.0, 0.0, 1.0), inter_min_nm=h_min, symmetry=sym)
    if not (axes and axes[0][1]["tilt_deg"] < _SAME_START_DEG):
        axes.append(("+Z", flat if flat.get("ok") else _moment_start(P)))
    period = 2.0 * np.pi / sym
    scale = _SAME_START * np.array([1, 1, 1, 1, 1, period, 1, 1, 1])
    out: list[tuple[str, dict, float]] = []
    for axis_label, ring in axes:
        v = _start_values(ring, units, opt)
        for half in (False, True):
            w = {**v, "phase": v["phase"] + (period / 2.0 if half else 0.0)}
            vec = _vector(w)
            dup = False
            for _l, other, _t in out:
                d = np.abs(vec - _vector(other))
                d[5] = abs((d[5] + period / 2.0) % period - period / 2.0)
                if np.all(d <= scale):
                    dup = True
                    break
            if not dup:
                out.append((axis_label + (", half period" if half else ""), w,
                            float(ring.get("tilt_deg", 0.0))))
    return out


#: A distinct optimum (diameter or inter-ring > this far, nm) within
#: :data:`_AMBIGUOUS_NATS` total nats of the reported one marks the particle
#: as ambiguous among the searched solutions. A warning, not a verdict.
_AMBIGUOUS_NM = 10.0
_AMBIGUOUS_NATS = 2.0


def _ambiguity(chosen: dict, candidates: list, n_pts: int) -> dict:
    """The best converged candidate structurally distinct from *chosen*.

    ``alt_dnll`` is its total-NLL gap to *chosen* (nats). It is a statement
    about the solutions the starts found: none found means "not detected", not
    that the optimum is unique, and *chosen* itself is not certified global."""
    out = dict(alt_dnll=float("nan"), alt_diameter=float("nan"), alt_inter=float("nan"),
               ambiguous=False)
    m0 = chosen["m"]
    distinct = [c for c in candidates
                if c is not chosen and c["finite"] and bool(c["res"].success)
                and (abs(2.0 * (c["m"]["radius"] - m0["radius"])) > _AMBIGUOUS_NM
                     or abs(c["m"]["inter"] - m0["inter"]) > _AMBIGUOUS_NM)]
    if not distinct:
        return out
    alt = min(distinct, key=lambda c: c["nll"])
    gap = (alt["nll"] - chosen["nll"]) * n_pts
    out.update(alt_dnll=float(gap), alt_diameter=float(2.0 * alt["m"]["radius"]),
               alt_inter=float(alt["m"]["inter"]), ambiguous=bool(gap <= _AMBIGUOUS_NATS))
    return out


def _at_bounds(m: dict, opt) -> str:
    """Parameters that ended on (within 1 % of the range of) a bound. A fit there
    is the best *allowed* answer, not an interior optimum, e.g. an inter-ring
    separation pinned at its maximum by an uncalibrated axial scale."""
    out = []
    for name, val, (lo, hi) in (("diameter", 2.0 * m["radius"], tuple(2.0 * b for b in opt["r_bounds"])),
                                ("inter", m["inter"], opt["d_bounds"]),
                                ("rim", m["rim"], opt["s_bounds"])):
        tol = 0.01 * (hi - lo)
        if hi > lo and val <= lo + tol:
            out.append(f"{name} min")
        elif hi > lo and val >= hi - tol:
            out.append(f"{name} max")
    if opt["tilt_max_deg"] > 0 and m["tilt_deg"] >= 0.99 * opt["tilt_max_deg"]:
        out.append("tilt max")
    if np.any(np.abs(m.get("shift_frac", np.zeros(3))) >= 0.99):
        out.append("centre shift")
    return ", ".join(out)


# --------------------------------------------------------------------------- #
# Fit
# --------------------------------------------------------------------------- #
def fit_npc_model(points, *, init_points=None, init_tid=None, subunit_init=True,
                  diameter_bounds=DEFAULT_DIAMETER_BOUNDS,
                  inter_bounds=DEFAULT_INTER_BOUNDS, rim_bounds=DEFAULT_RIM_BOUNDS,
                  tilt_max_deg=DEFAULT_TILT_MAX_DEG, max_center_shift=25.0,
                  symmetry=DEFAULT_SYMMETRY, background=0.1,
                  max_iter=1500, max_fev=3000) -> dict:
    """Maximum-likelihood fit of the canonical NPC to a particle's 3-D points.

    The optimizer runs from each start described in the module docstring (the
    searched double-ring axis, and +Z). Of the finite candidates the lowest
    negative log-likelihood is the answer. A converged candidate within
    :data:`_SAME_OPTIMUM_NATS` of it stands for it; otherwise the better
    unconverged one decides, and the fit is not ``ok``. ``inter_bounds[0] > 0``
    asserts two rings, in the axis search as in the model; with 0 a tilted
    single ring is admissible.

    ``subunit_init`` seeds the radius / n-fold phase / inter-ring from **LoG
    sub-unit** centres (the corners), detected on ``init_points`` + ``init_tid``
    (the raw localizations + trace ids; without a tid there are no sub-units and
    the double-ring estimate is the seed). This is initialization only: the fit
    still runs on *points*, but a local optimizer can end in a different optimum
    from a different start, so a seed can change the result.

    ``ok`` requires a finite, nondegenerate candidate AND optimizer convergence.
    Rejected candidates retain parameters and optimizer diagnostics for inspection;
    exhausting the iteration/evaluation budget is not scientific success.

    Returns a dict with ``ok``, ``diameter``, ``inter``, ``rim``, ``tilt_deg``,
    ``azimuth``, ``phase``, ``normal``, ``center``, quality metrics ``gof``
    (R² of point-to-nearest-corner residuals), ``rmse``, ``nrmse``, ``nll``, the
    chosen ``start`` with every start's outcome in ``starts``, and ``at_bound``
    (parameters that ended on a bound, comma-separated, ``""`` if none).
    """
    from scipy.optimize import minimize

    P = np.asarray(points, float)
    P = P[np.all(np.isfinite(P[:, :3]), axis=1), :3] if P.ndim == 2 and P.shape[1] >= 3 else \
        np.empty((0, 3))
    if P.shape[0] < max(2 * int(symmetry), 12):
        return dict(ok=False, candidate_valid=False, converged=False,
                    optimizer_status=None, optimizer_message="Too few finite points",
                    nit=0, nfev=0, n=int(P.shape[0]))

    n_pts = int(P.shape[0])
    r_bounds = (diameter_bounds[0] / 2.0, diameter_bounds[1] / 2.0)
    ext = np.ptp(P, axis=0)
    vol = float(max(np.prod(np.maximum(ext, 1.0)), 1.0))
    T = max(float(tilt_max_deg), 0.0)
    opt = dict(r_bounds=r_bounds, d_bounds=tuple(inter_bounds), s_bounds=tuple(rim_bounds),
               tilt_max_deg=T, max_shift=float(max_center_shift),
               symmetry=int(symmetry), background=float(background), bg_density=1.0 / vol)

    h_min = float(inter_bounds[0])
    units = None
    if subunit_init:
        units = _subunit_centers(init_points if init_points is not None else P, init_tid)
    free = _free_mask(opt)
    scale = _scales(opt)
    nm_bounds = [(None if lo is None else lo / s, None if hi is None else hi / s)
                 for (lo, hi), s in zip(_bounds(opt), scale)]
    nm_bounds = [b for b, f in zip(nm_bounds, free) if f]

    candidates = []
    for label, v, start_tilt in _starts(P, units, opt, h_min):
        ref = v["center"]
        p_full = _vector(v)
        for i, (lo, hi) in enumerate(_bounds(opt)):       # a fixed parameter sits on its bound
            if not free[i] and lo is not None:
                p_full[i] = lo
        if not free[3]:
            p_full[3:5] = 0.0
        res = minimize(_objective, p_full[free] / scale[free],
                       args=(p_full, free, scale, P - ref, opt), method="Nelder-Mead",
                       bounds=nm_bounds,
                       options=dict(maxiter=max_iter, maxfev=max_fev, xatol=_XATOL, fatol=_FATOL,
                                    initial_simplex=_initial_simplex(v, opt, free)))
        x = np.asarray(res.x, float).ravel()
        p = p_full.copy()
        if x.size == int(free.sum()):
            p[free] = x * scale[free]
        else:                                            # an optimizer that returned the full vector
            p = x * scale if x.size == p_full.size else np.full_like(p_full, np.nan)
        is_finite = bool(np.all(np.isfinite(p)) and np.isfinite(res.fun))
        c = dict(label=label, res=res, p=p, ref=ref, finite=is_finite, start_tilt=start_tilt)
        if is_finite:
            c["m"] = _decode(p, np.zeros(3), opt)
            c["nll"] = _neg_log_likelihood(p, P - ref, np.zeros(3), opt)
            c["penalty"] = _penalty(p, opt)
            fs = getattr(res, "final_simplex", None)
            c["spread"] = (dict(zip([n for n, f in zip(_PARAM_NAMES, free) if f],
                                    (np.ptp(fs[0], axis=0) * scale[free]).tolist()))
                           if fs is not None else {})
        else:
            c["nll"] = float("nan")
        candidates.append(c)

    def _diag(c):
        r = c["res"]
        return dict(converged=bool(r.success), optimizer_status=int(r.status),
                    optimizer_message=str(r.message), nit=int(r.nit), nfev=int(r.nfev))

    start_log = [dict(start=c["label"], start_tilt_deg=c["start_tilt"], nll=c["nll"],
                      converged=bool(c["res"].success), nit=int(c["res"].nit))
                 for c in candidates]
    finite = [c for c in candidates if c["finite"]]
    if not finite:
        return dict(ok=False, candidate_valid=False, n=n_pts, start=candidates[0]["label"],
                    starts=start_log, at_bound="", **_diag(candidates[0]))
    best = min(finite, key=lambda c: float(c["res"].fun))
    converged = [c for c in finite if c["res"].success]
    chosen = best
    if converged:
        best_conv = min(converged, key=lambda c: float(c["res"].fun))
        if (float(best_conv["res"].fun) - float(best["res"].fun)) * n_pts <= _SAME_OPTIMUM_NATS:
            chosen = best_conv
    diagnostics = _diag(chosen)
    m = dict(chosen["m"])
    m["shift_frac"] = chosen["p"][6:9] / max(float(max_center_shift), 1e-12)
    m["center"] = m["center"] + chosen["ref"]                # back to world frame
    m["at_bound"] = _at_bounds(m, opt)
    m.pop("shift_frac")
    m["start"] = chosen["label"]
    m["starts"] = start_log
    m.update(_ambiguity(chosen, finite, n_pts))
    # What conditional_uncertainty() needs to evaluate the same likelihood again.
    m["params"] = [float(v) for v in chosen["p"]]
    m["frame_origin"] = [float(v) for v in np.asarray(chosen["ref"], float)]
    m["fit_options"] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in opt.items()}

    corners = _model_world(m, int(symmetry))
    mind2 = ((P[:, None, :] - corners[None, :, :]) ** 2).sum(axis=-1).min(axis=1)
    rmse = float(np.sqrt(np.mean(mind2)))
    ss_res = float(np.sum(mind2))
    ss_tot = float(np.sum((P - P.mean(axis=0)) ** 2))
    gof = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    valid = bool(np.all(np.isfinite(corners)) and np.isfinite(gof) and
                 np.isfinite(rmse) and ss_tot > 0 and m["radius"] > 0)
    m.update(ok=valid and diagnostics["converged"], candidate_valid=valid, **diagnostics,
             diameter=2.0 * m["radius"], nll=float(chosen["nll"]),
             constraint_penalty=float(chosen["penalty"]), simplex_spread=chosen["spread"],
             rmse=rmse, nrmse=float(rmse / m["radius"]) if m["radius"] > 0 else float("nan"),
             gof=gof, n=int(P.shape[0]), symmetry=int(symmetry), n_free=int(free.sum()))
    return m


#: Conditional standard errors: the finite-difference steps compared (scaled
#: units), the largest relative disagreement between them, and the largest
#: condition number of the information matrix that is still used.
_SE_STEPS = (1e-3, 3e-3)
_SE_STABILITY = 0.10
_SE_MAX_CONDITION = 1e8


def _information(f, u0: np.ndarray, h: float) -> np.ndarray:
    """Central finite-difference Hessian of *f* at *u0* (scaled coordinates)."""
    k = u0.size
    H = np.empty((k, k))
    f0 = f(u0)
    E = np.eye(k) * h
    for i in range(k):
        H[i, i] = (f(u0 + E[i]) - 2.0 * f0 + f(u0 - E[i])) / h ** 2
        for j in range(i + 1, k):
            H[i, j] = H[j, i] = (f(u0 + E[i] + E[j]) - f(u0 + E[i] - E[j])
                                 - f(u0 - E[i] + E[j]) + f(u0 - E[i] - E[j])) / (4.0 * h ** 2)
    return H


def _curvature_verdict(H: np.ndarray) -> tuple[np.ndarray | None, str, float]:
    """``(covariance, reason, condition)``: the full inverse of the information
    matrix when it is finite, positive definite and well conditioned, else None
    and the reason. No absolute eigenvalues, floor or pseudoinverse."""
    if not np.all(np.isfinite(H)):
        return None, "curvature not finite", float("nan")
    w = np.linalg.eigvalsh(0.5 * (H + H.T))
    if w.min() <= 0:
        kind = "singular" if abs(w.min()) <= 1e-12 * max(abs(w.max()), 1.0) else "indefinite"
        return None, f"information matrix {kind} (not positive definite)", float("inf")
    cond = float(w.max() / w.min())
    if cond > _SE_MAX_CONDITION:
        return None, f"information matrix ill-conditioned (condition {cond:.1e})", cond
    return np.linalg.inv(0.5 * (H + H.T)), "", cond


def conditional_uncertainty(points, fit: dict) -> dict:
    """Standard errors of diameter and inter-ring separation **conditional on
    this optimum and the model**, from the observed information.

    The full covariance of all free parameters (the inverse of the Hessian of
    the total negative log-likelihood, in scaled coordinates) is transformed to
    physical units -- nuisance couplings included, not the reciprocal of the
    diagonal curvature; diameter = 2 · radius. Unavailable, with ``reason``,
    when the fit is not accepted, a parameter is on a bound (an active
    constraint), an ambiguity was detected, or the information matrix is not
    finite, not positive definite, ill-conditioned (condition >
    :data:`_SE_MAX_CONDITION`) or changes by more than
    :data:`_SE_STABILITY` between the finite-difference steps
    :data:`_SE_STEPS`."""
    out = {"available": False, "se_diameter": float("nan"), "se_inter": float("nan"),
           "label": "conditional on this optimum and the model"}
    if not fit.get("ok"):
        return {**out, "reason": "fit not accepted (not converged or invalid)"}
    if fit.get("at_bound"):
        return {**out, "reason": f"active constraint: {fit['at_bound']}"}
    if fit.get("ambiguous"):
        return {**out, "reason": "ambiguity detected among the searched solutions"}
    if "params" not in fit:
        return {**out, "reason": "fit carries no parameter vector"}
    P = np.asarray(points, float)
    P = P[np.all(np.isfinite(P[:, :3]), axis=1), :3]
    opt = {k: (tuple(v) if isinstance(v, list) else v) for k, v in fit["fit_options"].items()}
    p0 = np.asarray(fit["params"], float)
    Pc = P - np.asarray(fit["frame_origin"], float)
    free = _free_mask(opt)
    scale = _scales(opt)
    n = P.shape[0]

    def total_nll(uf):
        p = p0.copy()
        p[free] = uf * scale[free]
        return n * _neg_log_likelihood(p, Pc, np.zeros(3), opt)

    u0 = p0[free] / scale[free]
    names = [nm for nm, f in zip(_PARAM_NAMES, free) if f]
    ses = []
    for h in _SE_STEPS:
        cov, reason, cond = _curvature_verdict(_information(total_nll, u0, h))
        if cov is None:
            return {**out, "reason": reason, "condition": cond}
        se = np.sqrt(np.diag(cov)) * scale[free]
        ses.append(dict(zip(names, se)))
    a, b = ses
    for key in ("radius", "inter"):
        if key in a and abs(a[key] - b[key]) > _SE_STABILITY * max(a[key], b[key]):
            return {**out, "reason": "curvature unstable under the finite-difference step"}
    return {**out, "available": True, "reason": "", "condition": cond,
            "se_diameter": 2.0 * float(b["radius"]) if "radius" in b else 0.0,
            "se_inter": float(b["inter"]) if "inter" in b else 0.0}


def align_to_canonical(points, fit: dict, symmetry: int = DEFAULT_SYMMETRY) -> np.ndarray:
    """Map a particle into the canonical frame using its fit: un-tilt (normal→+Z
    about the centre), centre, then rotate by ``−phase`` to phase-lock the n-fold."""
    P = np.asarray(points, float)[:, :3]
    p0 = (rotation_a_to_b(fit["normal"], [0.0, 0.0, 1.0]) @ (P - fit["center"]).T).T
    ph = -float(fit["phase"])
    c, s = np.cos(ph), np.sin(ph)
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return (Rz @ p0.T).T


def canonical_transform_matrix(fit: dict) -> np.ndarray:
    """The 4×4 rigid transform that :func:`align_to_canonical` applies, as a
    matrix: ``x_canonical = M @ [x, y, z, 1]``.

    Exposed so multi-channel particle averaging can **replay a particle's fitted
    alignment onto the other overlay channels** — the reference (active) channel
    is what the NPC two-ring model is fit to, and the same rigid motion (un-tilt
    normal→+Z about the centre, then rotate −phase about Z) is propagated to the
    co-located points of the other channels. Rigid, so it composes cleanly.
    """
    R_tilt = np.asarray(rotation_a_to_b(fit["normal"], [0.0, 0.0, 1.0]), float)
    ph = -float(fit["phase"])
    c, s = np.cos(ph), np.sin(ph)
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    A = Rz @ R_tilt
    center = np.asarray(fit["center"], float).ravel()[:3]
    M = np.eye(4)
    M[:3, :3] = A
    M[:3, 3] = -A @ center
    return M


#: A fitted corner counts as occupied when a fitted point lies within this many
#: fitted rim widths (the corner's Gaussian sigma) of it, in 3-D.
OCCUPANCY_RIMS = 2.0
#: Flag "low occupancy" when fewer than this fraction of the fitted corners are
#: occupied (fewer than 6 of 16). A flag only. Measured on real 3-D NPC data:
#: accepted pores had a median of 9-10 of 16 corners occupied; this flags about
#: the lowest 5 % of the densely labelled sets (half would flag about a quarter).
QC_LOW_OCCUPANCY_FRACTION = 0.375


def corner_occupancy(points, fit: dict) -> dict:
    """How many of the fitted corners hold data. In the canonical frame of *fit*
    (:func:`align_to_canonical`) a corner is occupied when at least one of
    *points* lies within :data:`OCCUPANCY_RIMS` × rim of it. *points* are the
    support's unit -- trace centroids (:func:`occupancy_points`), so several noisy
    localizations of one emitter cannot support several corners. Returns
    ``occupied``, ``upper`` and ``lower`` (per ring; both 0 for a single ring) and
    ``corners`` (2·symmetry, or symmetry for one ring), or None values for an
    invalid fit."""
    none = {"occupied": None, "upper": None, "lower": None, "corners": None}
    if not fit.get("candidate_valid"):
        return none
    sym = int(fit.get("symmetry", DEFAULT_SYMMETRY))
    P = np.asarray(points, float)
    if P.ndim != 2 or P.shape[0] == 0:
        return none
    P = P[np.all(np.isfinite(P[:, :3]), axis=1), :3]
    C = npc_corner_centers(float(fit["radius"]), float(fit["inter"]), 0.0, sym)
    if P.shape[0] == 0:
        hit = np.zeros(C.shape[0], dtype=bool)
    else:
        A = align_to_canonical(P, fit, sym)
        reach = OCCUPANCY_RIMS * max(float(fit["rim"]), 1e-3)
        hit = (np.linalg.norm(A[:, None, :] - C[None, :, :], axis=-1) <= reach).any(axis=0)
    return {"occupied": int(hit.sum()), "upper": int(hit[C[:, 2] > 0].sum()),
            "lower": int(hit[C[:, 2] < 0].sum()), "corners": int(C.shape[0])}


#: What :func:`occupancy_points` counted, as recorded in ``occupancy_from``.
OCCUPANCY_TRACES = "trace centroids"
OCCUPANCY_NO_TIDS = "localizations (no trace ids)"
OCCUPANCY_BAD_TIDS = "localizations (trace ids do not match the points)"
OCCUPANCY_INVALID_TIDS = "localizations (trace ids missing or not finite)"
OCCUPANCY_FITTED = "fitted points (raw observations not given or not matching)"


def _invalid_trace_ids(t: np.ndarray) -> int:
    """How many trace ids are missing or not finite: NaN/±inf in a numeric
    array; None, NaN or ±inf in an object array. Integer, boolean and text ids
    are identities."""
    if t.dtype.kind in "fc":
        return int(np.count_nonzero(~np.isfinite(t)))
    if t.dtype.kind != "O":
        return 0
    bad = 0
    for v in t:
        if v is None:
            bad += 1
            continue
        try:
            bad += int(not np.isfinite(v))
        except TypeError:                     # a non-numeric id (text) is an identity
            pass
    return bad


def occupancy_points(fitted, observations=None, tid=None) -> tuple[np.ndarray, str]:
    """The points corner support is counted on, and what they are.

    The unit is the **trace centroid** (one per emitter on-event), whatever the
    likelihood fitted. *observations* / *tid* are the raw localizations behind
    *fitted* and their trace ids. They are used only when *fitted* is verifiably
    the same selection: the raw points themselves, or their grouping by *tid*
    (:func:`~minflux_viewer.analysis.particle_average.collapse_traces`).

    Trace centroids need a known identity for every localization. A missing or
    non-finite id (:func:`_invalid_trace_ids`) is no identity: grouping would
    merge all such localizations into one fictitious emitter. Such a particle is
    counted on its raw localizations instead (:data:`OCCUPANCY_INVALID_TIDS`),
    even when the fit used that grouping. One finite id for every localization is
    a genuine single trace.

    Otherwise the fitted points are counted, and the returned label says so: no
    raw observations, or ones that are not the fitted data
    (:data:`OCCUPANCY_FITTED`); raw points without trace ids
    (:data:`OCCUPANCY_NO_TIDS`); or trace ids of the wrong length
    (:data:`OCCUPANCY_BAD_TIDS`)."""
    P = np.asarray(fitted, float)
    if observations is None:
        return P, OCCUPANCY_FITTED
    raw = np.asarray(observations, float)
    is_raw = raw.shape == P.shape and np.array_equal(raw, P, equal_nan=True)
    t = None if tid is None else np.asarray(tid).ravel()
    if t is None or raw.ndim != 2 or t.size != raw.shape[0]:
        if not is_raw:
            return P, OCCUPANCY_FITTED
        return P, (OCCUPANCY_NO_TIDS if t is None else OCCUPANCY_BAD_TIDS)
    if raw.shape[0] == 0:
        return raw, OCCUPANCY_TRACES
    n_invalid = _invalid_trace_ids(t)
    # The arithmetic of particle_average.collapse_traces, without its fall-backs
    # (here one trace is one centroid). Its fall-backs return the raw points, so
    # trace-grouped input is either the raw points or exactly these groups (with
    # invalid ids, numpy groups them too: that is what such a fit used).
    try:
        uid, inv = np.unique(t, return_inverse=True)
    except TypeError:                         # ids that cannot be ordered (None among numbers)
        groups = None
    else:
        sums = np.zeros((uid.size, raw.shape[1]), dtype=float)
        np.add.at(sums, inv, raw)
        counts = np.bincount(inv, minlength=uid.size).astype(float)
        groups = sums / counts[:, None]
    if not (is_raw or (groups is not None and groups.shape == P.shape
                       and np.array_equal(groups, P, equal_nan=True))):
        return P, OCCUPANCY_FITTED
    if n_invalid or groups is None:
        return raw, OCCUPANCY_INVALID_TIDS
    return groups, OCCUPANCY_TRACES


#: A model comparison is decisive when the preferred model's AICc is lower than
#: every other compared model's by at least this much.
AICC_DECISIVE = 2.0


def aicc(fit: dict) -> float:
    """Small-sample Akaike criterion of a fit: ``2k + 2·NLL + 2k(k+1)/(n−k−1)``,
    with NLL the total negative log-likelihood (``n`` × the fit's mean ``nll``)
    and ``k`` its free parameters (``n_free``). NaN when undefined."""
    try:
        k, n = int(fit["n_free"]), int(fit["n"])
        nll = float(fit["nll"]) * n
    except (KeyError, TypeError, ValueError):
        return float("nan")
    if not np.isfinite(nll) or n - k - 1 <= 0:
        return float("nan")
    return float(2 * k + 2 * nll + 2 * k * (k + 1) / (n - k - 1))


#: Why a compared model has no AICc (``compare_models``' ``status``).
CMP_OK = "ok"
CMP_NO_FIT = "no valid fit"
CMP_NOT_CONVERGED = "not converged"
CMP_UNDEFINED = "AICc undefined"


def _comparison_entry(fit: dict) -> tuple[float, str, str]:
    """``(AICc, status, detail)`` of one compared fit. A fit that is not ``ok``
    (:data:`CMP_NO_FIT` / :data:`CMP_NOT_CONVERGED`, *detail* the optimizer's
    message) is an optimizer outcome, not evidence against its model; a converged
    fit can still have no AICc (:data:`CMP_UNDEFINED`: n − k − 1 ≤ 0 or a
    non-finite likelihood)."""
    if not fit.get("ok"):
        status = CMP_NOT_CONVERGED if fit.get("candidate_valid") else CMP_NO_FIT
        return float("nan"), status, str(fit.get("optimizer_message") or "")
    value = aicc(fit)
    if not np.isfinite(value):
        return float("nan"), CMP_UNDEFINED, ""
    return value, CMP_OK, ""


def compare_models(points, fit: dict, **fit_kw) -> dict:
    """The given fit (two rings at its symmetry) against the alternatives, each
    refitted to the same *points* with the same likelihood (*fit_kw*: the
    options of the given fit):

    * ``one_ring``: the inter-ring distance fixed at 0 (one parameter fewer);
    * ``fold_minus`` / ``fold_plus``: two rings at symmetry − 1 / + 1.

    Returns ``aicc`` and ``d_aicc`` (each model's AICc minus the given fit's;
    positive favours the given fit; NaN where either is unavailable), ``labels``,
    ``status`` / ``detail`` per model (:func:`_comparison_entry`), ``unavailable``
    (the models without an AICc) and ``complete`` (none). ``preferred`` is the
    lowest AICc among the available models. ``decisive`` (lower than every other
    model by :data:`AICC_DECISIVE`) needs a **complete** comparison: a model that
    did not converge might have been the better one, so an incomplete comparison
    is never decisive, and ``reason`` says what is missing. It changes no
    acceptance."""
    sym = int(fit.get("symmetry", DEFAULT_SYMMETRY))
    labels = {"base": f"two rings, {sym}-fold", "one_ring": f"one ring, {sym}-fold",
              "fold_minus": f"two rings, {sym - 1}-fold",
              "fold_plus": f"two rings, {sym + 1}-fold"}
    alternatives = {"one_ring": dict(fit_kw, inter_bounds=(0.0, 0.0), symmetry=sym),
                    "fold_minus": dict(fit_kw, symmetry=sym - 1),
                    "fold_plus": dict(fit_kw, symmetry=sym + 1)}
    if sym - 1 < 2:
        alternatives.pop("fold_minus")
        labels.pop("fold_minus")
    values, status, detail = {}, {}, {}
    values["base"], status["base"], detail["base"] = _comparison_entry(fit)
    for key, kw in alternatives.items():
        values[key], status[key], detail[key] = _comparison_entry(fit_npc_model(points, **kw))
    base = values["base"]
    missing = [k for k in values if status[k] != CMP_OK]
    out = {"aicc": values, "labels": labels, "status": status, "detail": detail,
           "d_aicc": {k: (v - base if np.isfinite(v) and np.isfinite(base) else float("nan"))
                      for k, v in values.items() if k != "base"},
           "unavailable": missing, "complete": not missing,
           "preferred": None, "decisive": False}
    if missing:
        out["reason"] = "incomplete: " + "; ".join(f"{labels[k]} {status[k]}" for k in missing)
    usable = {k: v for k, v in values.items() if status[k] == CMP_OK}
    if not usable:
        out["reason"] = "no compared model has an AICc"
        return out
    best = min(usable, key=lambda k: usable[k])
    others = [v for k, v in usable.items() if k != best]
    out.update(preferred=best, preferred_label=labels[best],
               decisive=(not missing and bool(others)
                         and min(others) - usable[best] >= AICC_DECISIVE))
    return out


#: Why the per-crop counts are not a population test.
POPULATION_NOTE = ("per-crop counts: crops can share observations, and their sources' "
                   "independence may be unknown, so they are not a test over independent pores")


def summarize_comparisons(compared: list) -> dict:
    """Per-crop counts over :func:`compare_models` results -- descriptive only.

    * ``preferred`` / ``decisive``: over the **complete** comparisons;
      ``incomplete``: how many lack an alternative (counted apart, never as a
      loss for the missing model).
    * ``coverage[key]``: per alternative, how many crops gave its AICc
      (``available`` of ``of``), why the others did not (``unavailable``: status →
      count) and how the available ones fell (``favours_base`` / ``favours_alternative``:
      a lead of at least :data:`AICC_DECISIVE`; ``within`` otherwise).

    No sum of AICc differences is formed: separately fitted crops are not
    independent observations when they share localizations or their sources'
    independence is unknown, so ``population_evidence_available`` is False and
    ``population_note`` says why."""
    complete = [c for c in compared if c.get("complete")]
    prefs: dict = {}
    for cmp in complete:
        label = cmp.get("preferred_label") or "none available"
        prefs[label] = prefs.get(label, 0) + 1
    coverage = {}
    for key in ("one_ring", "fold_minus", "fold_plus"):
        entries = [c for c in compared if key in c.get("status", {})]
        if not entries:
            continue
        d = [float(c["d_aicc"][key]) for c in entries if np.isfinite(c["d_aicc"][key])]
        reasons: dict = {}
        for c in entries:
            if c["status"][key] != CMP_OK:
                reasons[c["status"][key]] = reasons.get(c["status"][key], 0) + 1
        coverage[key] = {"label": entries[0]["labels"][key], "available": len(d),
                         "of": len(entries), "unavailable": reasons,
                         "favours_base": sum(1 for v in d if v >= AICC_DECISIVE),
                         "favours_alternative": sum(1 for v in d if v <= -AICC_DECISIVE),
                         "within": sum(1 for v in d if abs(v) < AICC_DECISIVE)}
    return {"compared": len(compared), "complete": len(complete),
            "incomplete": len(compared) - len(complete), "preferred": prefs,
            "decisive": sum(1 for c in complete if c["decisive"]),
            "decisive_threshold_aicc": AICC_DECISIVE, "coverage": coverage,
            "population_evidence_available": False, "population_note": POPULATION_NOTE}


def _row(i, n, fit) -> dict:
    diagnostics = {key: fit[key] for key in (
        "candidate_valid", "converged", "optimizer_status", "optimizer_message", "nit", "nfev")}
    diagnostics["start"] = fit.get("start", "")
    diagnostics["at_bound"] = fit.get("at_bound", "")
    nan = float("nan")
    diagnostics.update({k: fit.get(k, nan) for k in ("alt_dnll", "alt_diameter", "alt_inter")})
    diagnostics["ambiguous"] = "yes" if fit.get("ambiguous") else ""
    if not fit.get("candidate_valid"):
        nan = float("nan")
        return dict(particle=i, n_locs=n, diameter=nan, inter=nan, rim=nan, tilt=nan,
                    phase=nan, gof=nan, rmse=nan, nrmse=nan, accepted=False, **diagnostics)
    sym = int(fit.get("symmetry", DEFAULT_SYMMETRY))
    return dict(particle=i, n_locs=n, diameter=fit["diameter"], inter=fit["inter"],
                rim=fit["rim"], tilt=fit["tilt_deg"],
                phase=float(np.rad2deg(fit["phase"]) % (360.0 / sym)),
                gof=fit["gof"], rmse=fit["rmse"], nrmse=fit["nrmse"], accepted=False,
                **diagnostics)


def average_npc_geomfit(particles, *, init_particles=None, init_tids=None,
                        subunit_init=True, diameter_bounds=DEFAULT_DIAMETER_BOUNDS,
                        inter_bounds=DEFAULT_INTER_BOUNDS, rim_bounds=DEFAULT_RIM_BOUNDS,
                        tilt_max_deg=DEFAULT_TILT_MAX_DEG, symmetry=DEFAULT_SYMMETRY,
                        min_gof=0.0, progress=None, exclude=None, uncertainty=True, crop_boxes=None,
                        model_comparison=False, **fit_kw) -> dict:
    """Fit the canonical NPC to every particle, align accepted ones to the canonical
    frame and pool them. Returns the pooled ``points`` (+ ``average_loc``), a
    per-particle ``table`` (diameter/inter/rim/tilt/phase/gof/…), the per-particle
    ``fits`` and ``aligned`` points (parallel; for sub-selection re-pooling).

    ``init_particles`` / ``init_tids`` (parallel to *particles*) are the raw
    localizations + trace ids used only to seed each fit from LoG sub-units
    (``subunit_init``); *particles* itself is what the likelihood fits (raw or
    already trace-collapsed).

    *exclude* (``{index: reason}``) particles are fitted, for inspection, but
    not accepted or pooled; their row's ``qc`` gives the reason.

    With *uncertainty*, every accepted row also gets ``se_diameter`` /
    ``se_inter`` from :func:`conditional_uncertainty` -- or NaN with the reason
    in ``se_note``; the standard errors are conditional on that optimum and the
    model.

    Every valid fit's row gets ``occupied_corners`` (and per ring) from
    :func:`corner_occupancy`, counted on the trace centroids of the particle's
    raw localizations (*init_particles* / *init_tids*) whatever the likelihood
    fitted, and ``occupancy_from`` says what was counted
    (:func:`occupancy_points`); ``occupancy_from`` in the result counts the rows
    per kind. Below :data:`QC_LOW_OCCUPANCY_FRACTION` the row is flagged "low
    occupancy" -- a flag only. With *model_comparison* (off by default; about
    four times the fitting time) every accepted row also gets
    :func:`compare_models`' result -- ``model_pref`` (marked when incomplete or
    not decisive) and the ``d_aicc_*`` columns -- and ``model_comparison`` holds
    the per-crop counts (:func:`summarize_comparisons`). It never changes
    acceptance."""
    parts = [np.asarray(p, float) for p in particles]
    excl = {int(k): str(v) or "excluded" for k, v in (exclude or {}).items()}
    bad = [k for k in excl if not 0 <= k < len(parts)]
    if bad:
        raise ValueError(f"excluded particle index out of range: {bad}")
    out = {"points": np.empty((0, 3)), "average_loc": np.empty((0, 3)), "table": [],
           "fits": [], "aligned": [], "particle_transforms": [],
           "n_particles": len(parts), "n_accepted": 0,
           "min_gof": float(min_gof), "mode": "geomfit", "symmetry": int(symmetry)}
    pooled, table, fits, aligned, ptransforms = [], [], [], [], []
    compared: list = []
    occupancy_units: dict = {}
    total = len(parts)
    for i, P in enumerate(parts, start=1):
        if progress is not None:
            progress(i, total)
        ip = init_particles[i - 1] if (init_particles is not None and i - 1 < len(init_particles)) else None
        it = init_tids[i - 1] if (init_tids is not None and i - 1 < len(init_tids)) else None
        fit = fit_npc_model(P, init_points=ip, init_tid=it, subunit_init=subunit_init,
                            diameter_bounds=diameter_bounds, inter_bounds=inter_bounds,
                            rim_bounds=rim_bounds, tilt_max_deg=tilt_max_deg,
                            symmetry=symmetry, **fit_kw)
        fits.append(fit)
        row = _row(i, int(np.asarray(P).shape[0]), fit)
        box = crop_boxes[i - 1] if crop_boxes is not None else None
        add_box_flag(row, fit.get("center") if fit.get("candidate_valid") else None,
                     fit.get("radius", float("nan")), box)
        occ_points, occ_from = occupancy_points(P, ip, it)
        occ = corner_occupancy(occ_points, fit)
        row.update(occupied_corners=occ["occupied"], occupied_upper=occ["upper"],
                   occupied_lower=occ["lower"],
                   occupancy_from=occ_from if occ["occupied"] is not None else "")
        if occ["occupied"] is not None:
            occupancy_units[occ_from] = occupancy_units.get(occ_from, 0) + 1
        if occ["occupied"] is not None and occ["occupied"] < QC_LOW_OCCUPANCY_FRACTION * occ["corners"]:
            flags = str(row.get("flags") or "")
            row["flags"] = ", ".join(filter(None, (
                flags, f"low occupancy ({occ['occupied']}/{occ['corners']})")))
        row["qc"] = excl.get(i - 1, "")
        mat = None
        if fit.get("ok"):
            a = align_to_canonical(P, fit, symmetry)
            aligned.append(a)
            accepted = bool(np.isfinite(fit["gof"]) and fit["gof"] >= min_gof) and (i - 1) not in excl
            row["accepted"] = accepted
            if accepted:
                pooled.append(a[:, :3])
                mat = canonical_transform_matrix(fit)     # replayable onto other channels
                if uncertainty:
                    se = conditional_uncertainty(P, fit)
                    row.update(se_diameter=se["se_diameter"], se_inter=se["se_inter"],
                               se_note=se.get("reason", ""))
                if model_comparison:
                    cmp = compare_models(P, fit, init_points=ip, init_tid=it,
                                         subunit_init=subunit_init,
                                         diameter_bounds=diameter_bounds,
                                         inter_bounds=inter_bounds, rim_bounds=rim_bounds,
                                         tilt_max_deg=tilt_max_deg, **fit_kw)
                    compared.append(cmp)
                    label = cmp.get("preferred_label") or "none available"
                    if not cmp["complete"]:
                        label += " (not decisive; " + str(cmp.get("reason", "incomplete")) + ")"
                    elif not cmp["decisive"]:
                        label += " (not decisive)"
                    row["model_pref"] = label
                    for key in ("one_ring", "fold_minus", "fold_plus"):
                        row[f"d_aicc_{key}"] = cmp["d_aicc"].get(key, float("nan"))
        else:
            aligned.append(None)
        row.setdefault("se_diameter", float("nan"))
        row.setdefault("se_inter", float("nan"))
        row.setdefault("se_note", "")
        row.setdefault("model_pref", "")
        for key in ("one_ring", "fold_minus", "fold_plus"):
            row.setdefault(f"d_aicc_{key}", float("nan"))
        # Parallel to *particles*: the accepted particle's alignment matrix, else
        # None — so the other channels pool exactly the accepted particles.
        ptransforms.append(mat)
        table.append(row)
    out["table"], out["fits"], out["aligned"] = table, fits, aligned
    out["particle_transforms"] = ptransforms
    out["n_accepted"] = len(pooled)
    out["occupancy_from"] = occupancy_units
    out["model_comparison"] = None
    if model_comparison:
        out["model_comparison"] = summarize_comparisons(compared)
    if pooled:
        out["average_loc"] = np.vstack(pooled)
        out["points"] = out["average_loc"]
    return out
