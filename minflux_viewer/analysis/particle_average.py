"""
minflux_viewer.analysis.particle_average
=========================================
**Particle averaging** of detected objects (LocMoFit-style structure average).

Given a set of *particles* — small localization point clouds cropped from box
ROIs — this aligns them into a common frame and pools them into one averaged
super-particle. Two modes:

* **template-provided** — align every particle (2-D rigid: rotation + shift in
  XY) to a supplied geometry template image;
* **template-free** — start from the rotational average of all particles, then
  iterate *align-all → rebuild the reference from the aligned images, one weight
  per particle → repeat* (see :func:`average_template_free`); optionally with an
  n-fold symmetric reference (the NPC-assisted mode).

Alignment is done on the **XY projection** (image cross-correlation: brute-force
rotation search + FFT translation). The correlation is **finite-field**
(:class:`_Field`): the score of a shift is the overlap the same shift produces
when applied to the points, nothing wraps around the image edge, and a shift
can be limited to a disc (``max_shift_nm``). One pixel grid
(:func:`image_grid`) serves rendering, templates and reported shifts. With the
NPC double-ring preparation, :func:`npc_quality` keeps clear non-pores and
failed axes out of the average (generic averaging has no NPC criteria).
**Z is aligned translationally only**: each
particle's Z is centred on its own Z centroid, so the pooled cloud is 3-D-ready
while the registration stays 2-D. With ``correct_tilt`` each particle is first
untilted. ``tilt_axis="plane"`` uses the plane normal (PCA), right for flat
particles. ``tilt_axis="ring"`` uses the double-ring axis of
:func:`ring_axis.fit_double_ring` and centres on the ring centre and
**midplane** instead of the centroid. For two rings further apart than
``√2·radius`` the PCA normal lies in the ring plane, and a centroid sits nearer
the ring with more labelled sites.

Conventions
-----------
Images are indexed ``[x_bin, y_bin]`` (as :func:`render_points` produces them).
Rotation is applied in **point space** (exact, no image-rotation ambiguity); only
the translation comes from the image cross-correlation.

Pure NumPy/SciPy — Qt-free and unit-testable. Distances are in nm.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from ..core.execution import acquire_cpu_threads
from .geometry import rotation_a_to_b
from .particle_quality import add_box_flag, mark_score_outliers
from .ring_axis import fit_double_ring, untilt_matrix

#: Revision of each method's numerical behaviour, recorded with every run so a
#: result can be matched to the code that produced it. Bumped by every change
#: that alters what a method computes.
# template 3: sub-pixel/sub-angle refinement (``subpixel``) is the dialog's default for
# the template method since 1 December 2026; free/npc_free offer it as an option, off by
# default (their default computation is unchanged). The run settings record it.
ALGORITHM_REVISION = {"free": 2, "template": 3, "geomfit": 2, "npc_free": 1}
#: The modules whose source the run record hashes (all in this package).
_HASHED_MODULES = ("particle_average", "npc_geomfit", "ring_axis", "particle_overlap",
                   "particle_stats", "particle_quality", "precision_calculation")

#: Axial-tilt estimators for ``correct_tilt``: the plane normal (PCA) of a flat
#: particle, or the axis + midplane of a double ring (NPC).
TILT_AXES = ("plane", "ring")
DEFAULT_BOX_NM = 150.0
DEFAULT_PIXEL_NM = 3.0
DEFAULT_N_ANGLES = 36
DEFAULT_N_ITERS = 30
#: EM-style early-stop tolerance: stop when the relative improvement in the mean
#: alignment score (the objective) between iterations falls below this (like
#: scikit-learn ``GaussianMixture(tol=...)``). ``n_iter`` is then only a safety cap.
DEFAULT_CONV_TOL = 1e-4


def json_ready(x):
    """JSON-ready copy of *x* (numpy scalars/arrays → Python; NaN/inf → None)."""
    if isinstance(x, dict):
        return {str(k): json_ready(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_ready(v) for v in x]
    if isinstance(x, np.ndarray):
        return json_ready(x.tolist())
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def run_provenance(method: str, settings: dict, sources: list) -> dict:
    """What produced an averaging run, recorded with its result.

    * the application version, whether it runs frozen, and the Python, NumPy
      and SciPy versions;
    * :data:`ALGORITHM_REVISION` of *method*;
    * the SHA-256 of the averaging modules as loaded (``"unavailable"`` when
      their source is not readable, e.g. in a frozen build): a run from a
      modified source tree is recognisable without asking Git;
    * every *settings* value passed to the averager;
    * *sources*: one dict per particle (source dataset, ROI, point count,
      re-zero offset, source identity).
    """
    import datetime
    import hashlib
    import platform
    import sys

    import scipy

    from .. import __version__

    # By file, beside this one: importing them here would close import cycles
    # (particle_stats renders with this module).
    here = Path(str(__file__))
    modules = {}
    for name in _HASHED_MODULES:
        try:
            modules[name] = hashlib.sha256(here.with_name(f"{name}.py").read_bytes()).hexdigest()
        except (OSError, TypeError):
            modules[name] = "unavailable"
    return json_ready({
        "method": method, "algorithm_revision": ALGORITHM_REVISION.get(method),
        "app_version": __version__, "frozen": bool(getattr(sys, "frozen", False)),
        "python": platform.python_version(), "numpy": np.__version__,
        "scipy": scipy.__version__, "module_sha256": modules,
        "settings": dict(settings), "n_particles": len(sources), "particles": list(sources),
        "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    })


def _exclusions(exclude, n: int) -> dict:
    """Validated ``{index: reason}`` of particles kept out of an average."""
    out: dict = {}
    for k, reason in (exclude or {}).items():
        i = int(k)
        if not 0 <= i < n:
            raise ValueError(f"excluded particle index {i} out of range (0..{n - 1})")
        out[i] = str(reason) or "excluded"
    return out


def _wanted_workers(n_workers, n_tasks: int) -> int:
    """How many alignment workers to lease from the analysis budget
    (``core/execution.py``): ``None`` → as many as are free, never more than the
    task count (no point in more threads than particles). The per-particle
    alignment is FFT/histogram-bound and numpy/scipy release the GIL, so threads
    parallelise well without pickling the (potentially large) particle clouds."""
    cap = max(1, int(n_tasks))
    return cap if n_workers is None else max(1, min(int(n_workers), cap))


# --------------------------------------------------------------------------- #
# Axial tilt correction (per-particle PCA) — makes the image fitters 3-D-aware
# --------------------------------------------------------------------------- #


def estimate_tilt_normal(points):
    """Best-fit plane normal (PCA smallest-variance axis) + tilt vs +Z, degrees.

    Returns ``(+Z, 0.0)`` for planar / 2-D data (no out-of-plane spread) so the
    correction is a safe no-op there."""
    P = np.asarray(points, float)
    if P.ndim != 2 or P.shape[0] < 3 or P.shape[1] < 3:
        return np.array([0.0, 0.0, 1.0]), 0.0
    C = P[:, :3] - P[:, :3].mean(axis=0)
    if not np.any(np.abs(C[:, 2]) > 1e-9):          # flat 2-D data → no tilt
        return np.array([0.0, 0.0, 1.0]), 0.0
    _w, V = np.linalg.eigh(C.T @ C)
    normal = V[:, 0]                                 # smallest eigenvalue
    if normal[2] < 0:
        normal = -normal
    tilt = float(np.degrees(np.arccos(np.clip(abs(float(normal[2])), 0.0, 1.0))))
    return normal, tilt


def flatten_tilt(points):
    """Rotate a particle so its best-fit-plane normal points along +Z (un-tilt).

    Returns ``(rotated_points, tilt_deg)``. The XYZ block is rotated about the
    particle centroid; any extra columns pass through. No-op for 2-D / planar data."""
    P = np.asarray(points, float)
    if P.ndim != 2 or P.shape[1] < 3 or P.shape[0] < 3:
        return P, 0.0
    normal, tilt = estimate_tilt_normal(P)
    if tilt < 1e-9:
        return P, 0.0
    R = rotation_a_to_b(normal, [0.0, 0.0, 1.0])
    ctr = P[:, :3].mean(axis=0)
    out = P.copy()
    out[:, :3] = (R @ (P[:, :3] - ctr).T).T
    return out, tilt


def _check_tilt_axis(tilt_axis: str) -> None:
    if tilt_axis not in TILT_AXES:
        raise ValueError(f"tilt_axis must be one of {TILT_AXES}, not {tilt_axis!r}")


def _particle_prep(points, correct_tilt: bool, tilt_axis: str = "plane",
                   ring_options: dict | None = None):
    """Center (+ optionally untilt) one particle **and** return the 4×4 matrix
    that maps its original (re-zeroed) XYZ into the prepared frame.

    ``tilt_axis="ring"`` untilts about the fitted double-ring axis and centres on
    the ring centre + midplane (``ring_options`` go to
    :func:`ring_axis.fit_double_ring`). A particle the ring fit cannot handle
    (too few points) is only centred, and its tilt is reported as NaN.

    The matrix lets the *same* preparation be replayed on another channel's
    localizations (multi-channel averaging).

    Returns ``(points, tilt, matrix, ring)``: *ring* is the double-ring fit's
    outcome (``ok``, ``reason``, ``radius``, ``inter``, ``tilt_deg``, ``n``) when
    the ring axis was asked for, else None."""
    p = np.asarray(points, float)
    M = np.eye(4)
    work = p.copy()
    tilt = 0.0
    ring = None
    is_3d = work.ndim == 2 and work.shape[1] >= 3 and work.shape[0] >= 3
    if correct_tilt and tilt_axis == "ring":
        fit: dict = (fit_double_ring(work[:, :3], **(ring_options or {})) if is_3d
                     else {"ok": False, "reason": "needs 3-D points", "n": int(work.shape[0])})
        ring = {k: fit.get(k) for k in ("ok", "reason", "radius", "inter", "tilt_deg", "n", "center")}
        if fit.get("ok"):
            M = untilt_matrix(fit)
            work[:, :3] = apply_particle_transform(work[:, :3], M)
            return work, float(fit["tilt_deg"]), M, ring
        tilt = float("nan")                         # not estimated: centred only
    elif correct_tilt and is_3d:
        normal, tilt = estimate_tilt_normal(work)
        if tilt >= 1e-9:
            R = rotation_a_to_b(normal, [0.0, 0.0, 1.0])
            C = work[:, :3].mean(axis=0)
            Mt = np.eye(4)
            Mt[:3, :3] = R
            Mt[:3, 3] = -R @ C                          # rotate about the centroid
            M = Mt @ M
            work[:, :3] = (R @ (work[:, :3] - C).T).T
    c = np.zeros(3)
    if work.shape[0]:
        c[0], c[1] = work[:, 0].mean(), work[:, 1].mean()
        if work.shape[1] > 2:
            c[2] = work[:, 2].mean()
    Mc = np.eye(4)
    Mc[:3, 3] = -c
    M = Mc @ M
    work[:, 0] -= c[0]
    work[:, 1] -= c[1]
    if work.shape[1] > 2:
        work[:, 2] -= c[2]
    return work, tilt, M, ring


def _matrix_2d(theta_deg: float, dx_nm: float, dy_nm: float) -> np.ndarray:
    """4×4 matrix for a 2-D rigid transform (XY rotation about origin + shift; Z
    passes through) — the ``transform_points`` operation as a matrix."""
    th = np.deg2rad(theta_deg)
    c, s = np.cos(th), np.sin(th)
    M = np.eye(4)
    M[0, 0], M[0, 1] = c, -s
    M[1, 0], M[1, 1] = s, c
    M[0, 3], M[1, 3] = float(dx_nm), float(dy_nm)
    return M


def apply_particle_transform(points, matrix) -> np.ndarray:
    """Apply a 4×4 particle transform to ``(M, ≥2)`` points → ``(M, 3)`` nm."""
    P = np.asarray(points, float)
    if P.ndim != 2 or P.shape[0] == 0:
        return np.empty((0, 3))
    xyz = P[:, :3] if P.shape[1] >= 3 else np.column_stack([P[:, :2], np.zeros(P.shape[0])])
    h = np.column_stack([xyz, np.ones(xyz.shape[0])])
    return (np.asarray(matrix, float) @ h.T).T[:, :3]


def pool_transformed(particle_points, matrices) -> np.ndarray:
    """Pool a channel by applying each particle's 4×4 transform to its points."""
    pooled = []
    for pts, M in zip(particle_points, matrices):
        if pts is None or len(pts) == 0 or M is None:
            continue
        pooled.append(apply_particle_transform(pts, M))
    return np.vstack(pooled) if pooled else np.empty((0, 3))


def collapse_traces(points, tid) -> np.ndarray:
    """Collapse each MINFLUX trace (``tid``) to its centroid — **one point per
    molecule-blink** instead of one per localization.

    In MINFLUX the localizations sharing a ``tid`` are the iterative localizations
    of a *single emitter during one on-event*; they are highly correlated, so
    fitting/aligning on raw localizations over-counts long/bright molecules and
    biases the result toward them. Collapsing to trace centroids gives each
    molecule-blink one equal vote (denoised + far fewer points), which de-biases
    the average and speeds the fit. Falls back to the raw points when ``tid`` is
    missing, mis-sized or degenerate (≤1 group). Preserves the coordinate frame
    and dimensionality of *points*.
    """
    P = np.asarray(points, dtype=float)
    if tid is None or P.ndim != 2 or P.shape[0] == 0:
        return P
    t = np.asarray(tid).ravel()
    if t.size != P.shape[0]:
        return P
    uid, inv = np.unique(t, return_inverse=True)
    if uid.size <= 1 or uid.size == P.shape[0]:
        return P                                    # nothing to gain
    sums = np.zeros((uid.size, P.shape[1]), dtype=float)
    np.add.at(sums, inv, P)
    counts = np.bincount(inv, minlength=uid.size).astype(float)
    return sums / counts[:, None]


def _prepare_particles(particles, correct_tilt: bool, tilt_axis: str = "plane",
                       ring_options: dict | None = None, on_done=None):
    """Center (+ optionally untilt) each particle. Returns
    ``(centered, tilts, prep_matrices, rings)``; ``prep_matrices[i]`` maps the
    original re-zeroed particle into the prepared frame (for multi-channel
    replay); ``rings[i]`` is the double-ring fit's outcome (None without it).
    ``on_done()`` (optional) is called after each particle (progress)."""
    _check_tilt_axis(tilt_axis)
    prepared, tilts, mats, rings = [], [], [], []
    for p in particles:
        work, t, M, ring = _particle_prep(p, correct_tilt, tilt_axis, ring_options)
        prepared.append(work)
        mats.append(M)
        tilts.append(t)                 # per-particle (0.0 when not correcting)
        rings.append(ring)
        if on_done is not None:
            on_done()
    return prepared, tilts, mats, rings


#: NPC-mode quality check (ring preparation only). A ring radius outside this
#: range is not a nuclear pore: on the 3-D test acquisitions the ring fits of
#: real pores spanned 30.5-73.2 nm and a compact non-pore cluster gave 7.2 nm.
QC_RING_RADIUS_NM = (20.0, 90.0)
#: Fewer points than this is flagged (sparse), not excluded: the model fit needs
#: 16 (two per corner), an image alignment can still use fewer.
QC_SPARSE_POINTS = 16


def npc_quality(particles_c, rings, ring_options: dict | None = None):
    """NPC-mode verdicts from the double-ring preparation.

    Returns ``(exclude, flags)``: ``exclude`` maps an index to the reason it is
    kept out of the default average -- the ring axis could not be found, or the
    ring radius is not a pore's (:data:`QC_RING_RADIUS_NM`); ``flags[i]`` lists
    what is only reported: sparse, separation at the asserted floor (a single
    ring fits about as well), tilt at the cap. Only call it when the ring
    preparation was used; generic averaging has no NPC criteria."""
    opts = ring_options or {}
    floor = float(opts.get("inter_min_nm", 0.0))
    cap = float(opts.get("tilt_max_deg", 30.0))
    exclude: dict = {}
    flags: list = []
    for i, (p, ring) in enumerate(zip(particles_c, rings)):
        f = []
        n = int(np.asarray(p).shape[0])
        if n < QC_SPARSE_POINTS:
            f.append(f"sparse ({n} points)")
        if ring is None or not ring.get("ok"):
            why = (ring or {}).get("reason") or "no ring fit"
            exclude[i] = f"ring axis not found ({why})"
        else:
            r = float(ring.get("radius", float("nan")))
            lo, hi = QC_RING_RADIUS_NM
            if not np.isfinite(r) or r < lo:
                exclude[i] = f"compact: ring radius {r:.1f} nm < {lo:g} nm (not a pore)"
            elif r > hi:
                exclude[i] = f"oversized: ring radius {r:.1f} nm > {hi:g} nm (not a pore)"
            if floor > 0 and float(ring.get("inter", np.inf)) <= floor + 0.5:
                f.append("separation at floor")
            if cap > 0 and float(ring.get("tilt_deg", 0.0)) >= 0.99 * cap:
                f.append("tilt at cap")
        flags.append(f)
    return exclude, flags


def _mean_tilt(tilts) -> float:
    """Mean of the estimated tilts (NaN = not estimated is left out)."""
    t = np.asarray(tilts, float)
    t = t[np.isfinite(t)]
    return float(t.mean()) if t.size else 0.0


def image_particle_table(transforms, particles_c, tilts, exclude=None, infos=None,
                         rings=None, flags=None, crop_boxes=None, loo=None) -> list[dict]:
    """Per-particle alignment metrics for the image fitters (one row/particle).

    Columns mirror the NPC two-ring table's role: the fitted 2-D rigid transform
    (``angle``/``dx``/``dy``, ``shift_nm``; ``at_limit`` when the shift lies on
    the edge of the searched range), per-particle ``tilt`` (0 when not
    corrected), ``n_locs``, and the cross-correlation ``score`` (higher = better
    match to the reference/template). With the ring preparation: ``ring_radius``
    and ``ring_sep``. ``accepted`` is False and ``qc`` holds the reason for a
    particle in *exclude* (``{index: reason}``); it was aligned for inspection
    but neither shaped the reference nor entered the average. A particle with no
    usable point (none finite, or none inside the alignment field) has
    ``candidate_valid`` False (it cannot be accepted by hand) and no alignment
    (NaN angle, shift and score). ``aligned`` is False on a row that has no
    alignment at all -- that, or no reference could be learned; ``flags`` are
    reported only. ``loo_score`` (from *loo*, NaN when not given) is the score
    against a reference that leaves the particle itself out
    (:func:`leave_one_out_scores`; for a fixed template, the score itself);
    :func:`~minflux_viewer.analysis.particle_quality.mark_score_outliers` reads it."""
    excl = exclude or {}
    rows = []
    for i, t in enumerate(transforms):
        theta, dx, dy, score = t
        n = int(np.asarray(particles_c[i]).shape[0]) if i < len(particles_c) else 0
        info = (infos or [None] * len(transforms))[i] or {}
        ring = (rings or [None] * len(transforms))[i] or {}
        row = {"particle": i + 1, "n_locs": n, "angle": float(theta),
               "dx": float(dx), "dy": float(dy), "shift_nm": float(np.hypot(dx, dy)),
               "at_limit": "yes" if info.get("at_limit") else "",
               "tilt": float(tilts[i]) if i < len(tilts) else 0.0,
               "ring_radius": float(ring["radius"]) if ring.get("radius") is not None
               else float("nan"),
               "ring_sep": float(ring["inter"]) if ring.get("inter") is not None
               else float("nan"),
               "score": float(score),
               "loo_score": float(loo[i]) if loo is not None and i < len(loo) else float("nan"),
               "accepted": i not in excl,
               "qc": excl.get(i, ""),
               "flags": ", ".join((flags or [[]] * len(transforms))[i])}
        if infos is not None and not info.get("usable", True):
            row["candidate_valid"] = False
        if info.get("aligned") is False:
            row["aligned"] = False
        box = crop_boxes[i] if crop_boxes is not None else None
        add_box_flag(row, ring.get("center") if ring.get("ok") else None,
                     row["ring_radius"], box)
        rows.append(row)
    return rows


def geometry_outline(kind: str, params: dict, n: int = 96):
    """Outline geometry for a template *kind* → ``(marker_points|None, [polyline])``.

    For overlaying the fitted template on a particle in the inspector: a ring
    circle polyline (``ring``/``disk``/``gaussian``) or a ring + N corner markers
    (``npc``), all at z = 0, in nm."""
    phi = np.linspace(0.0, 2 * np.pi, n)
    if kind == "npc":
        r = float(params.get("diameter_nm", 100.0)) / 2.0
        fold = max(int(round(float(params.get("symmetry", 8)))), 1)
        ang = 2 * np.pi * np.arange(fold) / fold
        corners = np.column_stack([r * np.cos(ang), r * np.sin(ang), np.zeros(fold)])
        circle = np.column_stack([r * np.cos(phi), r * np.sin(phi), np.zeros(n)])
        return corners, [circle]
    r = (float(params.get("fwhm_nm", 40.0)) if kind == "gaussian"
         else float(params.get("diameter_nm", 100.0))) / 2.0
    circle = np.column_stack([r * np.cos(phi), r * np.sin(phi), np.zeros(n)])
    return None, [circle]


# --------------------------------------------------------------------------- #
# Particle helpers
# --------------------------------------------------------------------------- #
def center_particle(points) -> np.ndarray:
    """Centre a particle: XY on its centroid, Z (col 2, if present) on its own
    centroid — the translational Z alignment."""
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[0] == 0:
        return pts.reshape(-1, pts.shape[1] if pts.ndim == 2 else 3)
    out = pts.copy()
    out[:, 0] -= pts[:, 0].mean()
    out[:, 1] -= pts[:, 1].mean()
    if pts.shape[1] > 2:
        out[:, 2] -= pts[:, 2].mean()
    return out


def transform_points(points, theta_deg: float, dx_nm: float = 0.0, dy_nm: float = 0.0):
    """Rotate XY by ``theta_deg`` (about the origin) then translate. Other columns
    (e.g. Z) pass through unchanged."""
    pts = np.asarray(points, dtype=float).copy()
    if pts.shape[0] == 0:
        return pts
    th = np.deg2rad(theta_deg)
    c, s = np.cos(th), np.sin(th)
    x, y = pts[:, 0].copy(), pts[:, 1].copy()
    pts[:, 0] = c * x - s * y + dx_nm
    pts[:, 1] = s * x + c * y + dy_nm
    return pts


def image_grid(box_nm: float, pixel_nm: float) -> tuple[int, float]:
    """The alignment's one pixel grid: ``n`` pixels across the box and the pixel
    size actually used, ``box_nm / n`` -- equal to *pixel_nm* when the box is a
    whole number of pixels, otherwise the nearest size that is. Rendering,
    templates, blur widths and reported shifts all use it, so a lag of *k*
    pixels is reported as exactly ``k * box_nm / n`` nm."""
    n = max(int(round(box_nm / max(pixel_nm, 1e-6))), 8)
    return n, float(box_nm) / n


def _blur(img, sigma_px, axes_sigma=None):
    """Gaussian blur with zero outside the image (no reflection at its edges)."""
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(img, axes_sigma if axes_sigma is not None else sigma_px,
                           mode="constant")


def render_points(points_xy, box_nm: float, pixel_nm: float,
                  sigma_nm: float | None = None) -> np.ndarray:
    """Render centred XY points into a square ``box_nm`` image on
    :func:`image_grid` (Gaussian-blurred histogram). Returns an ``[x_bin, y_bin]``
    array."""
    n, px = image_grid(box_nm, pixel_nm)
    half = box_nm / 2.0
    edges = np.linspace(-half, half, n + 1)
    pts = np.asarray(points_xy, dtype=float)
    if pts.shape[0] == 0:
        return np.zeros((n, n))
    H, _, _ = np.histogram2d(pts[:, 0], pts[:, 1], bins=[edges, edges])
    if sigma_nm:
        H = _blur(H, max(sigma_nm / px, 0.5))
    return H


def geometry_template_image(kind: str, params: dict, box_nm: float,
                            pixel_nm: float, sigma_nm: float | None = None) -> np.ndarray:
    """A geometry template rendered to a box-sized image on :func:`image_grid`.

    ``kind`` ∈ {``ring``, ``disk``, ``gaussian``, ``npc``}. ``npc`` is a **ring of
    N Gaussian corner blobs** (``symmetry``-fold, default 8) — it breaks the plain
    ring's continuous rotational symmetry down to Cn, so template alignment can
    **phase-lock** each particle to the nearest corner and the average shows the N
    discrete NPC sub-units instead of a smeared ring."""
    n, px = image_grid(box_nm, pixel_nm)
    half = box_nm / 2.0
    c = (np.arange(n) + 0.5) * px - half                 # pixel centres of the grid
    xx, yy = np.meshgrid(c, c, indexing="ij")
    r = np.hypot(xx, yy)
    if kind == "ring":
        r0 = float(params.get("diameter_nm", 100.0)) / 2.0
        rim = max(float(params.get("rim_nm", 20.0)), px)
        img = np.exp(-((r - r0) ** 2) / (2.0 * rim ** 2))
    elif kind == "disk":
        r0 = float(params.get("diameter_nm", 80.0)) / 2.0
        edge = max(float(params.get("edge_nm", px)), px)
        img = 0.5 * (1.0 - np.tanh((r - r0) / edge))
    elif kind == "npc":                                  # ring of N corner blobs
        r0 = float(params.get("diameter_nm", 100.0)) / 2.0
        fold = max(int(round(float(params.get("symmetry", 8)))), 1)
        corner = max(float(params.get("corner_nm", 12.0)), px)
        img = np.zeros_like(r)
        for k in range(fold):
            ang = 2.0 * np.pi * k / fold
            cx0, cy0 = r0 * np.cos(ang), r0 * np.sin(ang)
            img = img + np.exp(-((xx - cx0) ** 2 + (yy - cy0) ** 2) / (2.0 * corner ** 2))
    else:  # gaussian
        fwhm = max(float(params.get("fwhm_nm", 40.0)), px)
        sigma = fwhm / 2.3548200450309493
        img = np.exp(-(r ** 2) / (2.0 * sigma ** 2))
    if sigma_nm:
        img = _blur(img, max(sigma_nm / px, 0.5))
    return img


def template_rotation_period(kind: str, params: dict) -> float:
    """Rotations (deg) after which a geometry template repeats: ``360/fold`` for
    the ``npc`` corner ring, else 360 (the ring/disk/Gaussian are searched over
    the full circle, as before). Searching one period gives the same number of
    angle steps a fold-times finer phase."""
    if kind == "npc":
        return 360.0 / max(int(round(float(params.get("symmetry", 8)))), 1)
    return 360.0


# --------------------------------------------------------------------------- #
# Alignment
# --------------------------------------------------------------------------- #
class _Field:
    """The finite field one alignment pass scores in.

    The box (``n`` pixels of :func:`image_grid`) sits in a canvas with a margin
    of ``m = ceil(n/2)`` pixels on every side; the template is zero outside the
    box. A particle is rendered on the whole canvas -- every point within the
    canvas' inscribed disc (radius ``half + m·px``; a disc, so what is counted
    does not depend on the rotation) -- and the FFT is at least the canvas wide.
    For a lag of at most ``m`` pixels per axis every template pixel then reads a
    canvas pixel, so nothing wraps: the score is exactly the overlap of the
    template with the particle *moved by that lag*, the same motion that is then
    applied to its points. (The former unpadded circular correlation let signal
    leaving one edge score at the opposite edge, which the applied translation
    does not do.) Lags may be restricted further to a disc of ``max_shift_nm``.
    """

    def __init__(self, box_nm, pixel_nm, sigma_nm, max_shift_nm=None):
        from scipy.fft import next_fast_len

        self.n, self.px = image_grid(box_nm, pixel_nm)
        self.half = box_nm / 2.0
        self.m = (self.n + 1) // 2
        self.width = self.n + 2 * self.m                    # canvas, pixels
        self.fft = next_fast_len(self.width, real=True)
        self.reach = self.half + self.m * self.px            # inscribed disc radius, nm
        self.sigma_px = max(sigma_nm / self.px, 0.5) if sigma_nm else 0.0
        self.edges = np.linspace(-self.reach, self.reach, self.width + 1)
        self.max_shift_nm = None if max_shift_nm is None else float(max_shift_nm)
        k = np.arange(self.fft)
        k = np.where(k < self.fft / 2, k, k - self.fft)       # signed lag of each FFT index
        kx, ky = np.meshgrid(k, k, indexing="ij")
        allowed = (np.abs(kx) <= self.m) & (np.abs(ky) <= self.m)
        if self.max_shift_nm is not None:
            allowed &= np.hypot(kx, ky) * self.px <= self.max_shift_nm + 1e-9
        self.allowed = allowed
        self.kx, self.ky = kx, ky

    def template(self, img: np.ndarray):
        """FFT and norm of a box image embedded in the canvas."""
        img = np.asarray(img, float)
        if img.shape != (self.n, self.n):
            raise ValueError(f"template is {img.shape}, the grid is {self.n}×{self.n}")
        canvas = np.zeros((self.width, self.width))
        canvas[self.m:self.m + self.n, self.m:self.m + self.n] = img
        return (np.fft.rfft2(canvas, s=(self.fft, self.fft)),
                float(np.linalg.norm(img)))

    def at_limit(self, kx: float, ky: float) -> bool:
        """The lag (pixels; fractional for a refined shift) lies on the edge of
        what was searched: within one pixel of the window or the field."""
        if max(abs(kx), abs(ky)) >= self.m:
            return True
        return (self.max_shift_nm is not None
                and float(np.hypot(kx, ky)) * self.px > self.max_shift_nm - self.px)

    def crop(self, canvas: np.ndarray, kx: int, ky: int) -> np.ndarray:
        """The box view of a canvas image moved by (kx, ky) pixels."""
        x0, y0 = self.m - kx, self.m - ky
        return canvas[x0:x0 + self.n, y0:y0 + self.n]


def _render_canvas(pts, field: _Field, angles) -> np.ndarray:
    """``(A, W, W)``: the particle rotated by each angle (point space), counted
    on the canvas and blurred -- the images the alignment scores."""
    th = np.deg2rad(np.asarray(angles, float))
    cos, sin = np.cos(th)[:, None], np.sin(th)[:, None]        # (A, 1)
    x, y = pts[:, 0][None, :], pts[:, 1][None, :]              # (1, M)
    xr = cos * x - sin * y                                     # (A, M)
    yr = sin * x + cos * y
    A = th.size
    a_idx = np.repeat(np.arange(A), pts.shape[0])
    H, _ = np.histogramdd(np.column_stack([a_idx, xr.ravel(), yr.ravel()]),
                          bins=[np.arange(A + 1) - 0.5, field.edges, field.edges])
    if field.sigma_px:
        H = _blur(H, None, axes_sigma=(0.0, field.sigma_px, field.sigma_px))
    return H


def _correlate(H: np.ndarray, template_f, field: _Field) -> np.ndarray:
    """``(A, F, F)`` overlap of the template with each canvas image moved by each
    lag (index ``lag mod F``); lags outside the searched range are ``-inf``.
    At an allowed lag k this equals ``sum(template * field.crop(H, *k))``."""
    g = np.fft.rfft2(H, s=(field.fft, field.fft), axes=(-2, -1))
    cc = np.fft.irfft2(template_f[None] * np.conj(g), s=(field.fft, field.fft), axes=(-2, -1))
    cc[:, ~field.allowed] = -np.inf
    return cc


def _parabola_offset(vm: float, v0: float, vp: float) -> float:
    """Offset (in steps, within +-0.5) of the vertex of the parabola through three
    equally spaced samples around a maximum; 0 when it is not a peak."""
    if not (np.isfinite(vm) and np.isfinite(v0) and np.isfinite(vp)):
        return 0.0
    den = vm - 2.0 * v0 + vp
    if not den < 0.0:
        return 0.0
    return float(np.clip(0.5 * (vm - vp) / den, -0.5, 0.5))


def _exact_score(pts, theta, dx, dy, template_img, template_norm, field: _Field):
    """The score of one transform, computed directly: the particle's points the
    search counts (those in the canvas' inscribed disc) rotated by *theta*
    (point space) and moved by (dx, dy) nm, rendered and blurred on the canvas
    **extended by the shift** (zero outside, as the search's blur), so no point
    leaves before the blur; their box view against the template, over the norms
    of the template and of the rotated, unmoved canvas image (as the FFT search
    normalises). This is the search's objective: the search blurs the unmoved
    canvas and reads the box at the lag, so at a whole-pixel lag this is the FFT
    search's own score for any blur width. Returns ``(score, box, norm)``."""
    pts = np.asarray(pts, float)
    pts = pts[np.all(np.isfinite(pts[:, :2]), axis=1)] if pts.shape[0] else pts
    pts = pts[np.hypot(pts[:, 0], pts[:, 1]) <= field.reach] if pts.shape[0] else pts
    th = np.deg2rad(float(theta))
    c, s = np.cos(th), np.sin(th)
    rot = np.column_stack([c * pts[:, 0] - s * pts[:, 1], s * pts[:, 0] + c * pts[:, 1]])
    norm = float(np.linalg.norm(_render_canvas(rot, field, [0.0])[0]))
    pad = int(np.ceil(max(abs(float(dx)), abs(float(dy))) / field.px)) + 1
    lim = field.reach + pad * field.px
    edges = np.linspace(-lim, lim, field.width + 2 * pad + 1)
    moved = rot + np.array([float(dx), float(dy)])
    H, _, _ = np.histogram2d(moved[:, 0], moved[:, 1], bins=[edges, edges])
    if field.sigma_px:
        H = _blur(H, field.sigma_px)
    o = pad + field.m
    box = H[o:o + field.n, o:o + field.n]
    if not norm or not template_norm:
        return 0.0, box, norm
    return float(np.sum(template_img * box) / (norm * template_norm)), box, norm


def _align_one(pts, template_f, template_norm, field: _Field, angles, want_image=False,
               template_img=None, subpixel=False, prev=None):
    """Rotation search for one particle against a precomputed canvas template.

    Returns ``((theta_deg, dx_nm, dy_nm, score), info)``; *info* holds ``lag``,
    the returned shift in pixels (fractional when refined), ``grid_lag``, the
    grid search's whole-pixel lag, ``at_limit`` of the returned shift, the norm of
    the particle's canvas image and, with *want_image*, its box view at the
    returned transform (exactly what was scored).

    **Batched over all angles**: all ``A`` rotations are rendered in one
    ``histogramdd`` + one blur + one batched ``rfft2``/``irfft2`` over the angle
    stack (points are rotated in point space).

    *subpixel* (needs *template_img*): refine the best lag (parabolic, per axis)
    and angle (parabolic over the circular angle profile) and re-score the
    refined transform exactly (:func:`_exact_score`); it replaces the grid's
    answer only when that exact score is higher than the grid's (both its search
    score and its exact re-score) and the shift stays inside the searched window
    -- otherwise the result is the grid's, unchanged. *prev* ``(theta, dx, dy)``
    competes on its exact score too, so a learned reference cannot lose a
    transform it had (the objective stays monotone with continuous transforms).
    ``info["refined"]`` says which was kept; ``lag`` and ``at_limit`` then
    describe that transform."""
    pts = np.asarray(pts, dtype=float)
    angles = np.asarray(angles, dtype=float)
    A = int(angles.size)
    empty = {"lag": (0, 0), "grid_lag": (0, 0), "at_limit": False, "norm": 0.0, "image": None,
             "usable": False}
    if pts.ndim != 2 or A == 0:
        return (float(angles[0]) if A else 0.0, 0.0, 0.0, 0.0), empty
    pts = pts[np.all(np.isfinite(pts[:, :2]), axis=1)] if pts.shape[0] else pts
    pts = pts[np.hypot(pts[:, 0], pts[:, 1]) <= field.reach] if pts.shape[0] else pts
    if pts.shape[0] == 0:
        return (float(angles[0]), 0.0, 0.0, 0.0), empty
    H = _render_canvas(pts, field, angles)
    cc = _correlate(H, template_f, field)
    flat = cc.reshape(A, -1)
    peak_lin = np.argmax(flat, axis=1)                        # first max per angle (C-order)
    peak_val = flat[np.arange(A), peak_lin]
    src_norm = np.sqrt(np.einsum("aij,aij->a", H, H))         # ‖particle on the canvas‖
    denom = src_norm * template_norm
    denom[denom == 0.0] = 1.0
    scores = peak_val / denom
    best = int(np.argmax(scores))                             # first angle achieving the max
    ix, iy = np.unravel_index(int(peak_lin[best]), (field.fft, field.fft))
    kx, ky = int(field.kx[ix, iy]), int(field.ky[ix, iy])
    info = {"lag": (kx, ky), "grid_lag": (kx, ky), "at_limit": field.at_limit(kx, ky),
            "norm": float(src_norm[best]), "usable": True,
            "image": field.crop(H[best], kx, ky).copy() if want_image else None}
    result = (float(angles[best]), float(kx * field.px), float(ky * field.px),
              float(scores[best]))
    if not subpixel or template_img is None:
        return result, info
    # Sub-pixel lag and sub-step angle around the grid's best, scored exactly.
    F = field.fft
    cb = cc[best]
    fx = _parabola_offset(cb[(ix - 1) % F, iy], cb[ix, iy], cb[(ix + 1) % F, iy])
    fy = _parabola_offset(cb[ix, (iy - 1) % F], cb[ix, iy], cb[ix, (iy + 1) % F])
    fa = (_parabola_offset(scores[(best - 1) % A], scores[best], scores[(best + 1) % A])
          if A >= 3 else 0.0)
    step = float(angles[1] - angles[0]) if A >= 2 else 0.0
    cand = (float(angles[best] + fa * step), float((kx + fx) * field.px),
            float((ky + fy) * field.px))
    inside = (max(abs(kx + fx), abs(ky + fy)) <= field.m
              and (field.max_shift_nm is None
                   or float(np.hypot(cand[1], cand[2])) <= field.max_shift_nm + 1e-9))
    # The bar is the grid answer's score: the search's and its direct re-score
    # are the same objective, and the higher of the two guards rounding.
    best_score = max(result[3], _exact_score(pts, result[0], result[1], result[2],
                                             template_img, template_norm, field)[0])
    chosen = None
    options: list[tuple[float, float, float]] = []
    if inside and (fx or fy or fa):
        options.append(cand)
    if prev is not None and all(np.isfinite(np.asarray(prev[:3], float))):
        options.append((float(prev[0]), float(prev[1]), float(prev[2])))
    for theta, dx, dy in options:
        s, box, norm = _exact_score(pts, theta, dx, dy, template_img, template_norm, field)
        if s > best_score:
            chosen, best_score = (theta, dx, dy, s, box, norm), s
    info["refined"] = chosen is not None
    if chosen is None:
        return result, info
    theta, dx, dy, s, box, norm = chosen
    lag = (dx / field.px, dy / field.px)
    info.update(norm=float(norm), image=box.copy() if want_image else None,
                lag=lag, at_limit=field.at_limit(*lag))
    return (float(theta), float(dx), float(dy), float(s)), info


def align_particle(points_xy, template_img, *, box_nm: float, pixel_nm: float,
                   angles, sigma_nm: float | None = None, max_shift_nm=None):
    """Best 2-D rigid transform aligning a particle's XY to ``template_img`` (a
    box image on :func:`image_grid`).

    Rotation is searched over ``angles`` (degrees) in point space; translation
    comes from the finite-field cross-correlation at each angle (see
    :class:`_Field`). Returns ``(theta_deg, dx_nm, dy_nm, score)``."""
    field = _Field(box_nm, pixel_nm, sigma_nm, max_shift_nm)
    tf, tn = field.template(template_img)
    return _align_one(np.asarray(points_xy, dtype=float), tf, tn, field, angles)[0]


def _align_all(particles_c, template, *, field: _Field, angles, executor, on_done=None,
               want_images=False, subpixel=False, prev=None):
    """Align every particle's XY to ``template`` (rotation search + finite-field
    shift), optionally in parallel via *executor*. The template FFT + norm are
    computed **once** here and shared across all particles. ``on_done()`` (if given)
    is called once per finished particle, in the calling thread (so it is safe for
    progress reporting). *subpixel* and *prev* (one previous transform per
    particle, or None) are passed to :func:`_align_one`. Returns
    ``(transforms, infos)`` in particle order."""
    template_f, template_norm = field.template(template)
    img = np.asarray(template, float) if subpixel else None
    prevs = list(prev) if prev is not None else [None] * len(particles_c)
    out: list = [None] * len(particles_c)
    if executor is None:
        for i, p in enumerate(particles_c):
            out[i] = _align_one(p[:, :2], template_f, template_norm, field, angles, want_images,
                                img, subpixel, prevs[i])
            if on_done is not None:
                on_done()
    else:
        futures = {
            executor.submit(_align_one, p[:, :2], template_f, template_norm, field, angles,
                            want_images, img, subpixel, prevs[i]): i
            for i, p in enumerate(particles_c)}
        for fut in as_completed(futures):
            out[futures[fut]] = fut.result()
            if on_done is not None:
                on_done()
    return [o[0] for o in out], [o[1] for o in out]


# --------------------------------------------------------------------------- #
# Averaging
# --------------------------------------------------------------------------- #
def _pool(particles_c, transforms) -> np.ndarray:
    pooled = []
    for p, (theta, dx, dy, _s) in zip(particles_c, transforms):
        ap = p.copy()
        ap[:, :2] = transform_points(p[:, :2], theta, dx, dy)
        pooled.append(ap)
    return np.vstack(pooled) if pooled else np.empty((0, 3))


#: The transform of a particle that has none (no usable point, or no reference).
_NO_ALIGNMENT = (float("nan"),) * 4


def _exclusions_for(particles_c, rings, correct_tilt, tilt_axis, ring_options, exclude,
                    field: _Field, override_qc=()):
    """The caller's exclusions, particles with no usable point, and -- with the
    ring preparation only -- the NPC-mode verdicts.

    A point is usable when it is finite and inside the alignment field (what the
    registration scores, :func:`_usable_xy`); a particle with none cannot be
    aligned, so it is excluded before any reference is learned. *override_qc*
    (indices) waives the NPC-mode verdict for those particles -- a verdict made
    elsewhere, e.g. a fit table's Accepted column; the flags of a particle it
    actually overrides say so -- but never the caller's exclusions or the lack
    of a usable point. Returns ``(exclude, flags, unusable)``."""
    excl = _exclusions(exclude, len(particles_c))
    unusable: set = set()
    for i, p in enumerate(particles_c):
        P = np.asarray(p, float)
        if P.ndim != 2 or P.shape[0] == 0 or not np.any(np.all(np.isfinite(P[:, :2]), axis=1)):
            excl.setdefault(i, "no usable points")
        elif _usable_xy(P, field).shape[0] == 0:
            excl.setdefault(i, f"no usable points: none within the alignment field "
                               f"({field.reach:.0f} nm of the centre)")
        else:
            continue
        unusable.add(i)
    flags: list = [[] for _ in particles_c]
    if correct_tilt and tilt_axis == "ring":
        qc, flags = npc_quality(particles_c, rings, ring_options)
        waive = {int(i) for i in (override_qc or ())}
        for i, why in qc.items():
            if i in waive and i not in unusable:
                flags[i] = [*flags[i], f"NPC check waived by verdict ({why})"]
            else:
                excl.setdefault(i, why)
    return excl, flags, unusable


def _withhold(unusable, transforms, infos) -> None:
    """No alignment for the particles that have no usable point (in place)."""
    for i in unusable:
        transforms[i] = _NO_ALIGNMENT
        infos[i] = {**(infos[i] or {}), "usable": False, "aligned": False}


def average_template_provided(particles, template_img, *, box_nm=DEFAULT_BOX_NM,
                              pixel_nm=DEFAULT_PIXEL_NM, n_angles=DEFAULT_N_ANGLES,
                              sigma_nm: float | None = None, correct_tilt: bool = False,
                              tilt_axis: str = "plane", ring_options: dict | None = None,
                              progress=None, n_workers=None, exclude=None,
                              max_shift_nm: float | None = None,
                              rotation_period_deg: float = 360.0, override_qc=(),
                              crop_boxes=None, subpixel: bool = False) -> dict:
    """Align every particle to a fixed template image and pool them.

    *subpixel* refines each particle's grid answer below one pixel and one angle
    step, kept only where it raises the exact score (:func:`_align_one`).

    ``correct_tilt`` first untilts each particle (3-D data) about its
    ``tilt_axis`` (see the module docstring); ``progress(done, total)``
    (optional) is called once per aligned particle, and before that once per
    particle of the ring preparation. ``n_workers`` (``None`` → all CPUs)
    parallelises the per-particle alignment across cores.

    *exclude* (``{index: reason}``) keeps particles out of the average; they
    are still aligned, for inspection. ``particle_transforms[i]`` is None for
    them (so other channels replay exactly the pooled particles), while
    ``candidate_transforms`` holds every particle's transform -- None for a
    particle with no usable point (none finite, or none inside the alignment
    field), which has no alignment and is always excluded.

    Registration is finite-field (:class:`_Field`): the scored overlap is the
    one the applied translation produces. ``max_shift_nm`` limits the shift to a
    disc; ``rotation_period_deg`` is the template's repeat
    (:func:`template_rotation_period`), searched with ``n_angles`` steps. With
    the ring preparation the NPC-mode check (:func:`npc_quality`) adds its
    exclusions, except for the particles in *override_qc* (a verdict made elsewhere).
    Optional *crop_boxes* records each original crop's width/height/angle; its
    ring-edge diagnostic never changes the alignment or acceptance."""
    period = float(rotation_period_deg)
    angles = np.linspace(0.0, period, int(n_angles), endpoint=False)
    sigma_nm = pixel_nm if sigma_nm is None else sigma_nm
    particles = list(particles)
    # Progress counts the ring preparation too (about 0.1 s a particle); the
    # cheap centring of the other preparations is not counted.
    n_prep = len(particles) if (correct_tilt and tilt_axis == "ring") else 0
    done = [0]
    steps = [n_prep + len(particles)]

    def _tick():
        done[0] += 1
        if progress is not None:
            progress(done[0], steps[0])

    particles_c, tilts, prep_mats, rings = _prepare_particles(
        particles, correct_tilt, tilt_axis, ring_options, on_done=_tick if n_prep else None)
    field = _Field(box_nm, pixel_nm, sigma_nm, max_shift_nm)
    excl, flags, unusable = _exclusions_for(particles_c, rings, correct_tilt, tilt_axis,
                                            ring_options, exclude, field, override_qc)
    total = len(particles_c)

    lease = acquire_cpu_threads(_wanted_workers(n_workers, total))
    executor = ThreadPoolExecutor(max_workers=lease.threads) if lease.threads > 1 else None
    try:
        transforms, infos = _align_all(particles_c, template_img, field=field, angles=angles,
                                       executor=executor, on_done=_tick, subpixel=subpixel)
    finally:
        if executor is not None:
            executor.shutdown(wait=True)
        lease.release()
    _withhold(unusable, transforms, infos)
    keep = [i for i in range(total) if i not in excl]
    pooled = _pool([particles_c[i] for i in keep], [transforms[i] for i in keep])
    avg_img = render_points(pooled[:, :2], box_nm, pixel_nm, sigma_nm) if pooled.size else \
        np.zeros_like(template_img)
    scores = np.array([t[3] for t in transforms])
    cand = [None if i in unusable else _matrix_2d(t[0], t[1], t[2]) @ M
            for i, (t, M) in enumerate(zip(transforms, prep_mats))]
    # A fixed template owes nothing to any particle: its score is already the
    # leave-one-out score.
    table = image_particle_table(transforms, particles_c, tilts, excl, infos, rings, flags,
                                 crop_boxes, loo=scores)
    rule = mark_score_outliers(table)
    return {"points": pooled, "average_image": avg_img, "template": template_img,
            "transforms": transforms,
            "particle_transforms": [None if i in excl else m for i, m in enumerate(cand)],
            "candidate_transforms": cand,
            "scores": scores, "n_particles": len(particles_c), "n_accepted": len(keep),
            "table": table, "score_outlier_rule": rule,
            "box_nm": box_nm, "pixel_nm": pixel_nm, "pixel_nm_effective": field.px,
            "max_shift_nm": max_shift_nm, "rotation_period_deg": period, "mode": "template",
            "subpixel": bool(subpixel), "mean_tilt_deg": _mean_tilt(tilts)}


#: How a template-free run ended. "fixed point": every transform repeated, so
#: the reference cannot change; "plateau": the score gained less than ``tol``
#: (relative); "iteration limit": ``n_iter`` reached; "score decreased": the
#: score fell, which the exact update rules out -- a fault signal, and the best
#: iterate is returned.
STOP_FIXED, STOP_PLATEAU, STOP_LIMIT, STOP_DECREASE = (
    "fixed point", "plateau", "iteration limit", "score decreased")
#: No run at all: every particle was kept out (no reference can be learned, no
#: particle is aligned; the table still has a row and reason for each), or the
#: input was empty.
STOP_NONE_LEFT, STOP_NO_INPUT = "no particle to learn from", "no input"


def _usable_xy(pts, field: _Field) -> np.ndarray:
    """Finite XY points inside the canvas' inscribed disc (what is scored)."""
    P = np.asarray(pts, float)
    if P.ndim != 2 or P.shape[0] == 0:
        return np.empty((0, 2))
    P = P[np.all(np.isfinite(P[:, :2]), axis=1), :2]
    return P[np.hypot(P[:, 0], P[:, 1]) <= field.reach]


def _rotational_start(parts, field: _Field) -> np.ndarray:
    """The seed-free initial reference: the box views of all particles, each
    divided by the norm of its canvas image (equal weight per particle), summed
    and averaged over rotation (its radial profile spread over the box)."""
    acc = np.zeros((field.n, field.n))
    for p in parts:
        xy = _usable_xy(p, field)
        if xy.shape[0] == 0:
            continue
        H = _render_canvas(xy, field, [0.0])[0]
        norm = float(np.linalg.norm(H))
        if norm > 0:
            acc += field.crop(H, 0, 0) / norm
    c = (np.arange(field.n) + 0.5) * field.px - field.half
    r = np.hypot(*np.meshgrid(c, c, indexing="ij"))
    ring = np.floor(r / field.px).astype(int)
    profile = np.bincount(ring.ravel(), weights=acc.ravel()) / np.maximum(
        np.bincount(ring.ravel()), 1)
    return profile[ring] / max(len(parts), 1)


def _symmetrised_reference(parts, transforms, norms, fold: int, field: _Field,
                           sigma_nm) -> np.ndarray:
    """The Cn-symmetric reference: every aligned particle (weight 1/its canvas
    norm) rendered at the ``fold`` rotations, exactly in point space, one blur."""
    edges = np.linspace(-field.half, field.half, field.n + 1)
    acc = np.zeros((field.n, field.n))
    for p, t, norm in zip(parts, transforms, norms):
        if not norm:
            continue
        moved = transform_points(_usable_xy(p, field), t[0], t[1], t[2])
        for j in range(fold):
            q = transform_points(moved, 360.0 * j / fold)
            H, _, _ = np.histogram2d(q[:, 0], q[:, 1], bins=[edges, edges])
            acc += H / norm
    if field.sigma_px:
        acc = _blur(acc, field.sigma_px)
    return acc / (len(parts) * fold)


def _consensus_contributions(parts, transforms, infos, fold: int, field: _Field) -> list:
    """Each learning particle's share ``cᵢ`` of the consensus reference of the
    returned iterate, so that ``Σ cᵢ / N`` is the reference an update would make:
    its scored box image over its canvas norm (generic), or -- with ``fold`` --
    its own term of :func:`_symmetrised_reference` (the blur is linear, so the
    per-particle terms add up to that reference exactly)."""
    zero = np.zeros((field.n, field.n))
    out: list = []
    if not fold:
        for inf in infos:
            ok = inf.get("norm", 0.0) > 0 and inf.get("image") is not None
            out.append(inf["image"] / inf["norm"] if ok else zero)
        return out
    edges = np.linspace(-field.half, field.half, field.n + 1)
    for p, t, inf in zip(parts, transforms, infos):
        norm = inf.get("norm", 0.0)
        acc = np.zeros((field.n, field.n))
        if norm:
            moved = transform_points(_usable_xy(p, field), t[0], t[1], t[2])
            for j in range(fold):
                q = transform_points(moved, 360.0 * j / fold)
                H, _, _ = np.histogram2d(q[:, 0], q[:, 1], bins=[edges, edges])
                acc += H / norm
            if field.sigma_px:
                acc = _blur(acc, field.sigma_px)
        out.append(acc / fold)
    return out


def leave_one_out_scores(contributions, images, norms) -> np.ndarray:
    """Each particle's score against the consensus of all the OTHER particles:
    ``⟨C₋ᵢ, Aᵢ⟩ / (‖C₋ᵢ‖ ‖Sᵢ‖)`` with ``C₋ᵢ = (Σⱼ cⱼ − cᵢ) / (N − 1)`` -- the same
    normalised overlap the alignment scores, with the particle's own share taken
    out of the reference. NaN without an image or norm, and for every particle
    when N < 2."""
    n = len(contributions)
    out = np.full(n, np.nan)
    if n < 2:
        return out
    total = np.sum(np.asarray(contributions, float), axis=0)
    for i, (c, A, s) in enumerate(zip(contributions, images, norms)):
        if A is None or not s:
            continue
        ref = (total - c) / (n - 1)
        rn = float(np.linalg.norm(ref))
        if rn > 0:
            out[i] = float(np.sum(ref * A) / (rn * s))
    return out


def average_template_free(particles, *, box_nm=DEFAULT_BOX_NM, pixel_nm=DEFAULT_PIXEL_NM,
                          n_angles=DEFAULT_N_ANGLES, n_iter=DEFAULT_N_ITERS,
                          tol=DEFAULT_CONV_TOL, sigma_nm: float | None = None,
                          correct_tilt: bool = False, tilt_axis: str = "plane",
                          ring_options: dict | None = None, progress=None,
                          n_workers=None, exclude=None, max_shift_nm: float | None = None,
                          rotation_period_deg: float = 360.0,
                          reference_symmetry: int | None = None, override_qc=(),
                          crop_boxes=None, subpixel: bool = False) -> dict:
    """Reference-free 2-D averaging: *align all → rebuild the reference → repeat*.

    *subpixel*: as in :func:`average_template_provided`; each particle's previous
    transform competes on its exact score too, so the objective still cannot
    decrease with continuous transforms.

    **The objective** is the mean alignment score
    ``J(T, g) = mean_i ⟨T, A_i(g_i)⟩ / (‖T‖ ‖S_i‖)``: ``A_i`` is particle *i*'s
    box view under its transform ``g_i`` -- exactly the image the finite-field
    search scored -- and ``S_i`` its whole canvas image. Each particle therefore
    weighs the same, however many points it has.

    * **Start** (no seed particle): the rotational average of all particles'
      normalised box views, so no single particle sets the first reference.
    * **Reference update**: ``T ← mean_i A_i / ‖S_i‖``, the exact maximiser of
      ``J`` for the current transforms (Cauchy–Schwarz). The search grid (angles
      and lags) is the same every iteration and contains the previous
      transforms, so ``J`` cannot decrease.
    * **Stop** (``status``): fixed point (every transform repeated, so the
      reference cannot change), plateau (relative gain ≤ ``tol``), iteration
      limit, or score decreased (a fault; the best iterate is returned).
      ``converged`` is True for the first two. ``tol <= 0`` disables both early
      stops and always runs ``n_iter`` (the decrease check stays).

    The objective is the 2-D image correlation only, with no symmetry: with
    sparse labelling the reference can gather the brightest corners into one
    sector. A rising score does not show the structure is right.

    ``reference_symmetry=k`` (the NPC-assisted mode, never a default) projects
    each new reference onto Ck in point space; search one period
    (``rotation_period_deg=360/k``). Every particle is still pooled once. That
    projection breaks the exact monotonicity argument: there ``J`` is only
    measured, and the best iterate is kept.

    ``correct_tilt`` first untilts each particle (3-D data) about its
    ``tilt_axis`` (see the module docstring); ``progress(done, total)``
    (optional) is called per particle-alignment (``total = n_iter ×
    n_particles``, plus one step per particle of the ring preparation; the bar
    simply finishes early on convergence). ``n_workers``
    (``None`` → all CPUs) parallelises the per-particle alignment within each
    iteration; iterations stay sequential (each needs the previous reference).

    *exclude* (``{index: reason}``) particles take no part in learning the
    reference: not in the start, not in any update, not in the score. They are
    aligned to the returned reference for inspection only and are not pooled
    (``particle_transforms[i]`` None; ``candidate_transforms`` holds every
    particle's). Registration, ``max_shift_nm``, ``rotation_period_deg``, the
    NPC-mode check, *override_qc* and particles with no usable point are as in
    :func:`average_template_provided`.

    When every particle is kept out, no reference can be learned and nothing is
    aligned: the status is :data:`STOP_NONE_LEFT`, and the table, the transforms
    (NaN) and the transform lists (None) still hold one entry per particle, with
    its reason. An empty input gives :data:`STOP_NO_INPUT` and an empty table."""
    angles = np.linspace(0.0, float(rotation_period_deg), int(n_angles), endpoint=False)
    sigma_nm = pixel_nm if sigma_nm is None else sigma_nm
    fold = int(reference_symmetry) if reference_symmetry else 0
    particles = list(particles)
    n_it = max(int(n_iter), 1)
    # Progress counts the ring preparation too. Until the exclusions are known the
    # total is an upper estimate (every particle learning); it then only shrinks,
    # so the bar jumps forward, never back.
    n_prep = len(particles) if (correct_tilt and tilt_axis == "ring") else 0
    done = [0]
    steps = [n_prep + n_it * len(particles)]

    def _tick():
        done[0] += 1
        if progress is not None:
            progress(done[0], steps[0])

    particles_c, tilts, prep_mats, rings = _prepare_particles(
        particles, correct_tilt, tilt_axis, ring_options, on_done=_tick if n_prep else None)
    field = _Field(box_nm, pixel_nm, sigma_nm, max_shift_nm)
    excl, flags, unusable = _exclusions_for(particles_c, rings, correct_tilt, tilt_axis,
                                            ring_options, exclude, field, override_qc)
    keep = [i for i in range(len(particles_c)) if i not in excl]
    if not keep:
        n = len(particles_c)
        none_t = [_NO_ALIGNMENT] * n
        none_i = [{"usable": i not in unusable, "aligned": False} for i in range(n)]
        none_table = image_particle_table(none_t, particles_c, tilts, excl, none_i, rings,
                                          flags, crop_boxes)
        return {"points": np.empty((0, 3)), "average_image": np.zeros((field.n, field.n)),
                "template": np.zeros((field.n, field.n)), "transforms": none_t,
                "particle_transforms": [None] * n, "candidate_transforms": [None] * n,
                "scores": np.full(n, np.nan),
                "table": none_table, "score_outlier_rule": mark_score_outliers(none_table),
                "n_particles": n, "n_accepted": 0, "iterations": 0, "converged": False,
                "status": STOP_NONE_LEFT if n else STOP_NO_INPUT, "score_history": [],
                "reference_symmetry": fold or None, "box_nm": box_nm, "pixel_nm": pixel_nm,
                "pixel_nm_effective": field.px, "max_shift_nm": max_shift_nm,
                "rotation_period_deg": float(rotation_period_deg), "mode": "free",
                "mean_tilt_deg": _mean_tilt(tilts)}
    learn = [particles_c[i] for i in keep]
    template = _rotational_start(learn, field)
    history: list[float] = []
    tol = float(tol)
    steps[0] = n_prep + n_it * len(learn) + len(excl)

    def _same(a, b) -> bool:
        return all(x[0] == y[0] and x[1] == y[1] and x[2] == y[2] for x, y in zip(a, b))

    lease = acquire_cpu_threads(_wanted_workers(n_workers, len(particles_c)))
    executor = ThreadPoolExecutor(max_workers=lease.threads) if lease.threads > 1 else None
    status = STOP_LIMIT
    best: tuple | None = None                 # (score, transforms, infos, reference)
    try:
        prev_score, prev_trans = None, None
        for _ in range(n_it):
            learned, learned_info = _align_all(learn, template, field=field, angles=angles,
                                               executor=executor, on_done=_tick,
                                               want_images=True, subpixel=subpixel,
                                               prev=prev_trans if subpixel else None)
            score = float(np.mean([t[3] for t in learned]))
            history.append(score)
            if best is None or score > best[0]:
                best = (score, learned, learned_info, template)
            if tol > 0 and prev_trans is not None and _same(learned, prev_trans):
                status = STOP_FIXED
                break
            if prev_score is not None and score < prev_score - 1e-12 * max(abs(prev_score), 1.0):
                status = STOP_DECREASE
                break
            if tol > 0 and prev_score is not None and score - prev_score <= tol * abs(prev_score):
                status = STOP_PLATEAU
                break
            norms = [inf["norm"] for inf in learned_info]
            if fold:
                template = _symmetrised_reference(learn, learned, norms, fold, field, sigma_nm)
            else:
                acc = np.zeros((field.n, field.n))
                for inf in learned_info:
                    if inf["norm"] > 0 and inf["image"] is not None:
                        acc += inf["image"] / inf["norm"]
                template = acc / len(learn)
            prev_score, prev_trans = score, learned
        assert best is not None
        _score, learned, learned_info, template = best
        # Excluded particles: aligned to the returned reference for inspection only.
        inspected, inspected_info = (
            _align_all([particles_c[i] for i in sorted(excl)], template, field=field,
                       angles=angles, executor=executor, on_done=_tick, subpixel=subpixel)
            if excl else ([], []))
    finally:
        if executor is not None:
            executor.shutdown(wait=True)
        lease.release()
    transforms: list = [None] * len(particles_c)
    infos: list = [None] * len(particles_c)
    for i, t, inf in zip(keep, learned, learned_info):
        transforms[i], infos[i] = t, {k: v for k, v in inf.items() if k != "image"}
    for i, t, inf in zip(sorted(excl), inspected, inspected_info):
        transforms[i], infos[i] = t, inf
    _withhold(unusable, transforms, infos)
    # Leave-one-out scores of the learning particles against the consensus of the
    # returned iterate's images (the reference an update would make; at a fixed
    # point the returned reference itself). Excluded particles shaped no
    # reference: they get none here (their own score already leaves them out).
    loo = np.full(len(particles_c), np.nan)
    contribs = _consensus_contributions(learn, learned, learned_info, fold, field)
    loo[keep] = leave_one_out_scores(contribs, [inf.get("image") for inf in learned_info],
                                     [inf.get("norm", 0.0) for inf in learned_info])
    pooled = _pool(learn, learned)
    avg_img = render_points(pooled[:, :2], box_nm, pixel_nm, sigma_nm)
    cand = [None if i in unusable else _matrix_2d(t[0], t[1], t[2]) @ M
            for i, (t, M) in enumerate(zip(transforms, prep_mats))]
    table = image_particle_table(transforms, particles_c, tilts, excl, infos, rings, flags,
                                 crop_boxes, loo=loo)
    rule = mark_score_outliers(table)
    return {"points": pooled, "average_image": avg_img, "template": template,
            "transforms": transforms,
            "particle_transforms": [None if i in excl else m for i, m in enumerate(cand)],
            "candidate_transforms": cand,
            "scores": np.array([t[3] for t in transforms]),
            "table": table, "score_outlier_rule": rule,
            "n_particles": len(particles_c), "n_accepted": len(keep),
            "iterations": len(history), "status": status,
            "converged": status in (STOP_FIXED, STOP_PLATEAU), "score_history": history,
            "reference_symmetry": fold or None, "box_nm": box_nm,
            "pixel_nm": pixel_nm, "pixel_nm_effective": field.px, "max_shift_nm": max_shift_nm,
            "rotation_period_deg": float(rotation_period_deg), "mode": "free",
            "subpixel": bool(subpixel), "mean_tilt_deg": _mean_tilt(tilts)}


def average_particles(particles, *, mode="free", template_img=None, **kwargs) -> dict:
    """Dispatch to template-provided or template-free averaging."""
    if mode == "template":
        if template_img is None:
            raise ValueError("template mode requires template_img")
        return average_template_provided(particles, template_img, **kwargs)
    return average_template_free(particles, **kwargs)
