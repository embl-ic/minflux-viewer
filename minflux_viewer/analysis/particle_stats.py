"""
minflux_viewer.analysis.particle_stats
=======================================
What a particle-average run's per-particle results say about the population,
and what they do not.

* :func:`run_summary` -- one line of counts for every method (accepted / input,
  kept out by the checks, on a bound, ambiguous, at the shift limit, sharing
  observations).
* :func:`independence` -- which accepted crops can be treated as independent.
  An overlap group number alone does not show it: comparisons the identity
  check could not decide (overlap *unknown*, also behind a stronger *shared* or
  *candidate* status) may hide shared observations across groups. Crops linked
  by such a comparison are drawn together, as one **independent group**, and
  the result says so; crops without any recorded comparison evidence leave
  independence unestablished, and nothing that needs it is computed.
* :func:`group_bootstrap` -- a percentile interval for a statistic of the
  accepted crops that resamples those **independent groups**, not crops: crops
  that share (or may share) localizations are not independent, so they are
  drawn together. With fewer than :data:`MIN_GROUPS` groups the interval is
  *unavailable*, never a zero-width or falsely tight one.
* :func:`population_summary` -- the model fit's median diameter and inter-ring
  separation with such intervals, and their sensitivity to the ambiguous fits
  (left out, or replaced by their alternative optimum).
* :func:`split_halves` -- two halves made of whole independent groups, so no
  observation is (or may be) in both; unavailable with too few groups.

**The estimand.** The median is over the *selected crop fits*. Resampling
groups accounts for their dependence; it does not turn the crops into an
equally weighted population of biological pores, and it covers neither model
bias nor selection bias. Every result says so in its ``estimand`` text.

Qt-free numerical diagnostics; FRC reuses the precision analysis helpers.
"""

from __future__ import annotations

import numpy as np

from .particle_quality import QC_BOX_MARGIN_NM as QC_BOX_MARGIN_NM
from .particle_quality import box_margin_nm as box_margin_nm

#: Fewer independent overlap groups than this: no interval, no split-half.
MIN_GROUPS = 8

ESTIMAND = ("median over the selected crop fits; the interval reflects resampling of "
            "overlap groups given the model and the selection, not model or selection bias")


def _f(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return v


def run_summary(table: list) -> dict:
    """Counts behind the one-line run summary, and the line itself."""
    rows = list(table or [])
    acc = [r for r in rows if r.get("accepted")]
    counts = {
        "input": len(rows),
        "accepted": len(acc),
        "kept_out_by_checks": sum(1 for r in rows if not r.get("accepted") and r.get("qc")),
        "at_bound": sum(1 for r in acc if r.get("at_bound")),
        "ambiguous": sum(1 for r in acc if r.get("ambiguous")),
        "at_shift_limit": sum(1 for r in acc if r.get("at_limit")),
        "sharing_observations": sum(1 for r in rows if r.get("overlap") in
                                    ("duplicate", "conflict", "shared", "candidate")),
        "overlap_unknown": sum(1 for r in rows if r.get("overlap") == "unknown"),
        "z_scaling_unset": sum(1 for r in rows if r.get("z_scaling_source") == "default"
                              and r.get("source_num_dim") == 3),
        "at_box_edge": sum(1 for r in rows if r.get("box_edge")),
        "score_outliers": sum(1 for r in acc if r.get("score_outlier")),
        "low_occupancy": sum(1 for r in acc if "low occupancy" in str(r.get("flags") or "")),
    }
    parts = [f"{counts['accepted']} accepted / {counts['input']} input"]
    for key, text in (("kept_out_by_checks", "kept out by the checks"),
                      ("at_bound", "on a parameter bound"),
                      ("ambiguous", "ambiguous"),
                      ("at_shift_limit", "at the shift limit"),
                      ("sharing_observations", "share observations"),
                      ("overlap_unknown", "overlap unknown"),
                      ("z_scaling_unset", "with an unset Z scaling factor (axial sizes apparent)"),
                      ("at_box_edge", "ring reaches the box edge"),
                      ("score_outliers", "score outlier(s)"),
                      ("low_occupancy", "with low corner occupancy")):
        if counts[key]:
            parts.append(f"{counts[key]} {text}")
    return {"counts": counts, "text": " · ".join(parts)}


def _int_or_none(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def independence(rows) -> dict:
    """Independent groups of *rows* (the crops a statistic is computed over).

    Each row must carry the overlap check's evidence
    (:meth:`~minflux_viewer.analysis.particle_overlap.OverlapRow.as_table`):
    ``group``, ``overlap_sig`` and ``overlap_unresolved``. Rows of one overlap
    group belong together; so do rows whose comparison could not be decided
    (a row's unresolved signatures, against every row of those signatures).
    The independent groups are the connected components of both links.

    Returns ``units`` (one int per row, or None when not every row has the
    evidence), ``n_units``, ``n_overlap_groups``, ``established`` (True only
    when no undecided comparison joins two overlap groups, i.e. the overlap
    groups themselves are independent) and, when not, a ``reason`` (no
    evidence: nothing that needs independence is computed) or a ``note`` (the
    groups merged over undecided comparisons)."""
    rows = list(rows)
    n = len(rows)
    missing = [i for i, r in enumerate(rows)
               if _int_or_none(r.get("overlap_sig")) is None
               or _int_or_none(r.get("group")) is None
               or not isinstance(r.get("overlap_unresolved"), (list, tuple))]
    if missing:
        return {"units": None, "n_units": 0, "n_overlap_groups": 0, "established": False,
                "reason": (f"{len(missing)} of {n} crop(s) carry no overlap comparison "
                           "evidence, so their independence cannot be established")}
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def join(members):
        if len(members) < 2:
            return
        r0 = find(members[0])
        for m in members[1:]:
            rm = find(m)
            if rm != r0:
                parent[max(r0, rm)] = min(r0, rm)
                r0 = min(r0, rm)

    by_group: dict = {}
    by_sig: dict = {}
    unresolved: dict = {}
    for i, r in enumerate(rows):
        by_group.setdefault(int(r["group"]), []).append(i)
        s = int(r["overlap_sig"])
        by_sig.setdefault(s, []).append(i)
        unresolved.setdefault(s, set()).update(int(t) for t in r["overlap_unresolved"])
    for members in by_group.values():
        join(members)
    for s, ts in unresolved.items():
        for t in ts:
            if t in by_sig:
                join(by_sig[s] + (by_sig[t] if t != s else []))
    labels: dict = {}
    units = np.asarray([labels.setdefault(find(i), len(labels)) for i in range(n)], np.int64)
    n_units, n_groups = len(labels), len(by_group)
    out = {"units": units, "n_units": n_units, "n_overlap_groups": n_groups,
           "established": n_units == n_groups}
    if n_units != n_groups:
        joined = sum(1 for u in set(units.tolist())
                     if len({int(rows[i]["group"]) for i in np.flatnonzero(units == u)}) > 1)
        out["note"] = (f"comparisons that could not be decided (overlap unknown) join "
                       f"{n_groups} overlap groups into {n_units} independent group(s), "
                       f"{joined} of which span several overlap groups: crops that may share "
                       "observations are drawn together")
    return out


def group_bootstrap(values, groups, *, n_boot: int = 2000, seed: int = 0, level: float = 0.95,
                    stat=np.median) -> dict:
    """Percentile interval of ``stat(values)`` resampling whole groups.

    Returns ``available``; when available ``estimate`` and ``ci`` = (lo, hi);
    always ``n_crops``, ``n_groups``, ``n_boot``, ``seed``, ``estimand``, and a
    ``reason`` when unavailable (too few groups or values)."""
    v = np.asarray(values, float)
    g = np.asarray(groups)
    ok = np.isfinite(v)
    v, g = v[ok], g[ok]
    uniq = np.unique(g)
    out = {"available": False, "n_crops": int(v.size), "n_groups": int(uniq.size),
           "n_boot": int(n_boot), "seed": int(seed), "estimand": ESTIMAND,
           "estimate": float(stat(v)) if v.size else float("nan"), "ci": None}
    if uniq.size < MIN_GROUPS:
        out["reason"] = (f"only {uniq.size} independent group(s) of crops; "
                         f"an interval needs at least {MIN_GROUPS}")
        return out
    members = [v[g == u] for u in uniq]
    rng = np.random.default_rng(seed)
    draws = np.empty(int(n_boot))
    for b in range(int(n_boot)):
        pick = rng.integers(0, uniq.size, uniq.size)
        draws[b] = stat(np.concatenate([members[k] for k in pick]))
    alpha = (1.0 - level) / 2.0
    lo, hi = np.quantile(draws, [alpha, 1.0 - alpha])
    if not hi > lo:
        out["reason"] = "the resampled statistic did not vary (no interval can be given)"
        return out
    out.update(available=True, ci=(float(lo), float(hi)), level=float(level))
    return out


def population_summary(table: list, *, n_boot: int = 2000, seed: int = 0) -> dict:
    """The model fit's accepted crops: median diameter and inter-ring separation
    with group-bootstrap intervals, and their mode sensitivity.

    Mode sensitivity: the medians again with the ambiguous fits left out, and
    with each ambiguous fit's alternative optimum (``alt_diameter``,
    ``alt_inter``) in its place -- how much the population answer depends on
    which of near-equal optima a fit reported.

    The intervals resample the :func:`independence` groups. ``overlap_known``
    is True only when the overlap groups are independent; when undecided
    comparisons join them, the joined groups are resampled (``independence``
    holds the note); without comparison evidence no interval is computed (the
    medians remain, descriptive)."""
    rows = [r for r in (table or []) if r.get("accepted")
            and np.isfinite(_f(r.get("diameter"))) and np.isfinite(_f(r.get("inter")))]
    ind = independence(rows)
    out = {"n_accepted_crops": len(rows), "n_groups": int(ind["n_units"]),
           "n_overlap_groups": int(ind["n_overlap_groups"]), "estimand": ESTIMAND,
           "overlap_known": bool(ind["established"]),
           "independence": {k: v for k, v in ind.items() if k != "units"}}
    for key in ("diameter", "inter"):
        vals = np.array([_f(r[key]) for r in rows])
        if ind["units"] is None:
            boot = {"available": False, "n_crops": int(vals.size), "n_groups": 0,
                    "n_boot": int(n_boot), "seed": int(seed), "estimand": ESTIMAND,
                    "estimate": float(np.median(vals)) if vals.size else float("nan"),
                    "ci": None, "reason": ind["reason"]}
        else:
            boot = group_bootstrap(vals, ind["units"], n_boot=n_boot, seed=seed)
        amb = np.array([bool(r.get("ambiguous")) for r in rows])
        alt = np.array([_f(r.get(f"alt_{key}")) for r in rows])
        swapped = np.where(amb & np.isfinite(alt), alt, vals)
        out[key] = {**boot,
                    "median_without_ambiguous": float(np.median(vals[~amb])) if (~amb).any()
                    else float("nan"),
                    "median_with_alternatives": float(np.median(swapped)) if vals.size
                    else float("nan"),
                    "n_ambiguous": int(amb.sum())}
    return out


def describe_population(summary: dict) -> str:
    """A few lines for the table window / Log."""
    ind = summary.get("independence") or {}
    lines = [f"Population of {summary['n_accepted_crops']} accepted crop fit(s) in "
             f"{summary['n_groups']} independent group(s):"]
    if ind.get("reason") or ind.get("note"):
        lines.append(f"  independence: {ind.get('reason') or ind.get('note')}")
    for key, name in (("diameter", "diameter"), ("inter", "inter-ring")):
        s = summary.get(key) or {}
        if not s:
            continue
        est = s.get("estimate", float("nan"))
        if s.get("available"):
            lo, hi = s["ci"]
            ci = f"{100 * s['level']:.0f}% interval {lo:.1f}–{hi:.1f} nm"
        else:
            ci = f"interval unavailable: {s.get('reason', '')}"
        sens = ""
        if s.get("n_ambiguous"):
            sens = (f"; {s['n_ambiguous']} ambiguous: {s['median_without_ambiguous']:.1f} nm "
                    f"without them, {s['median_with_alternatives']:.1f} nm with their "
                    "alternatives")
        lines.append(f"  median {name} {est:.1f} nm ({ci}){sens}")
    lines.append(f"  ({summary['estimand']}.)")
    return "\n".join(lines)


def register_onto(points_ref, points_mov, *, box_nm: float, pixel_nm: float, sigma_nm: float,
                  n_angles: int = 72, rotation_period_deg: float = 360.0):
    """Rigidly register one half average onto the other (XY rotation + shift,
    both first centred on their XY medians), as a learned reference's pose is
    arbitrary. Returns ``(ref, moved, transform)``."""
    from .particle_average import align_particle, render_points, transform_points

    ref = np.asarray(points_ref, float)[:, :3].copy()
    mov = np.asarray(points_mov, float)[:, :3].copy()
    ref[:, :2] -= np.median(ref[:, :2], axis=0)
    mov[:, :2] -= np.median(mov[:, :2], axis=0)
    template = render_points(ref[:, :2], box_nm, pixel_nm, sigma_nm)
    angles = np.linspace(0.0, float(rotation_period_deg), int(n_angles), endpoint=False)
    th, dx, dy, score = align_particle(mov[:, :2], template, box_nm=box_nm, pixel_nm=pixel_nm,
                                       angles=angles, sigma_nm=sigma_nm)
    mov[:, :2] = transform_points(mov[:, :2], th, dx, dy)
    return ref, mov, {"theta_deg": th, "dx_nm": dx, "dy_nm": dy, "score": score}


def image_agreement(points_a, points_b, *, box_nm: float, pixel_nm: float,
                    sigma_nm: float) -> float:
    """Pearson correlation of the two halves' rendered XY images, a descriptive
    agreement (1 = identical images); not a resolution certificate."""
    from .particle_average import render_points

    a = render_points(np.asarray(points_a, float)[:, :2], box_nm, pixel_nm, sigma_nm).ravel()
    b = render_points(np.asarray(points_b, float)[:, :2], box_nm, pixel_nm, sigma_nm).ravel()
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def half_frc_grid(box_nm: float, pixel_nm: float = 1.0) -> tuple[int, float]:
    """One centred XY grid for particle-half FRC, never coarser than 1 nm.

    Refuse an excessive grid rather than silently coarsen the requested pixel.
    """
    from .precision_calculation import FRC_MAX_IMAGE_PX

    if not np.isfinite(box_nm) or box_nm <= 0:
        raise ValueError("FRC box must be positive and finite")
    if not np.isfinite(pixel_nm) or not 0 < pixel_nm <= 1.0:
        raise ValueError("Particle-half FRC pixel must be in (0, 1] nm")
    n = max(8, int(np.ceil(box_nm / pixel_nm)))
    if n > FRC_MAX_IMAGE_PX:
        raise ValueError(f"Particle-half FRC needs {n} pixels per side; limit is {FRC_MAX_IMAGE_PX}")
    return n, float(box_nm / n)


def half_frc_bytes(box_nm: float, pixel_nm: float = 1.0) -> int:
    """Conservative grid/FFT scratch estimate, excluding input/pooled points."""
    n, _ = half_frc_grid(box_nm, pixel_nm)
    return int(256 * n * n + 16 * 1024**2)


def half_frc(points_a, points_b, box_nm: float, pixel_nm: float = 1.0):
    """XY FRC of two already formed, independently grouped particle halves.

    Histogram both on the same fine grid without blur, then reuse the radial
    FRC, smoothing and 1/7 crossing from the precision analysis. No further
    random localization split is made. A missing crossing yields NaN, with
    the sampling limit stated; it is not a measured resolution. This assesses
    reconstruction agreement, not localization precision or biological truth.
    """
    from .precision_calculation import (
        FRC_THRESHOLD,
        FRCResult,
        _frc_crossing,
        _radial_frc,
        _rfft_ring_index,
        _smooth_frc,
    )

    n, pixel = half_frc_grid(box_nm, pixel_nm)
    edges = np.linspace(-box_nm / 2, box_nm / 2, n + 1)
    images, counts = [], []
    for points in (points_a, points_b):
        pts = np.asarray(points, float)
        if pts.ndim != 2 or pts.shape[1] < 2:
            raise ValueError("Each particle half must be an (N, 2+) point array")
        xy = pts[:, :2]
        ok = np.isfinite(xy).all(axis=1) & (np.abs(xy) <= box_nm / 2).all(axis=1)
        counts.append(int(ok.sum()))
        images.append(np.histogram2d(xy[ok, 1], xy[ok, 0], bins=(edges, edges))[0])
    out = FRCResult(
        freq_inv_nm=np.empty(0), frc_mean=np.empty(0), frc_std=np.empty(0),
        threshold=FRC_THRESHOLD, resolution_nm=float("nan"), crossing_freq=float("nan"),
        pixel_size_nm=pixel, image_px=n, n_locs=sum(counts), n_repeats=1, status="",
        mode="particle halves", n_points=sum(counts))
    if min(counts) < 20:
        out.status = f"Too few points inside the FRC field: halves have {counts[0]} / {counts[1]} (need 20 each)."
        return out
    ring, rmax = _rfft_ring_index(n)
    curve = _radial_frc(images[0], images[1], ring, rmax)
    freq = np.arange(curve.size) / box_nm
    keep = freq <= 0.8 * freq[-1]
    out.freq_inv_nm, out.frc_mean = freq[keep], curve[keep]
    out.frc_std = np.zeros_like(out.frc_mean)
    qc = _frc_crossing(out.freq_inv_nm, _smooth_frc(out.frc_mean), FRC_THRESHOLD)
    if np.isfinite(qc) and qc > 0:
        out.crossing_freq = float(qc)
        out.resolution_nm = float(1.0 / qc)
    else:
        out.status = "No 1/7 crossing within the sampled frequencies; resolution is unresolved at this sampling."
    return out


def split_halves(rows: list, *, seed: int = 0) -> dict:
    """Two halves of the accepted rows, made of whole :func:`independence` groups.

    Returns ``available``, ``a`` and ``b`` (row indices into *rows*),
    ``n_groups``, ``independence``; without comparison evidence, or with fewer
    than :data:`MIN_GROUPS` groups, it is unavailable, with a ``reason`` --
    never two halves that share (or may share) observations or are too small
    to compare."""
    idx = [i for i, r in enumerate(rows) if r.get("accepted")]
    ind = independence([rows[i] for i in idx])
    out = {"available": False, "a": [], "b": [], "n_groups": int(ind["n_units"]),
           "seed": int(seed), "n_accepted_crops": len(idx),
           "independence": {k: v for k, v in ind.items() if k != "units"}}
    if ind["units"] is None:
        out["reason"] = ind["reason"]
        return out
    groups = ind["units"]
    uniq = np.unique(groups)
    if uniq.size < MIN_GROUPS:
        note = f" ({ind['note']})" if ind.get("note") else ""
        out["reason"] = (f"only {uniq.size} independent group(s) of crops; two halves need "
                         f"at least {MIN_GROUPS}{note}")
        return out
    order = np.random.default_rng(seed).permutation(uniq)
    half_a = set(order[0::2].tolist())
    out["a"] = [i for i, gg in zip(idx, groups) if gg in half_a]
    out["b"] = [i for i, gg in zip(idx, groups) if gg not in half_a]
    out["available"] = True
    return out
