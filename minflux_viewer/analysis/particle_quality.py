"""Diagnostic-only checks shared by particle-average methods."""

import numpy as np

#: A fitted ring closer than this to its original crop boundary may be clipped.
QC_BOX_MARGIN_NM = 5.0


def box_margin_nm(center, radius, crop_box) -> float:
    """Smallest clearance of centre ± radius in the crop's own XY axes.

    The fitted centre is relative to the original crop centre, before alignment.
    Missing crop geometry or an unavailable fit gives NaN, never a clear verdict.
    This circular envelope is a diagnostic only; it does not change acceptance.
    """
    if crop_box is None or center is None:
        return float("nan")
    xy = np.asarray(center, dtype=float).ravel()[:2]
    if xy.size != 2 or not np.isfinite(xy).all() or not np.isfinite(radius):
        return float("nan")
    width, height = float(crop_box["width_nm"]), float(crop_box["height_nm"])
    angle = np.deg2rad(float(crop_box["angle_deg"]))
    if not np.isfinite([width, height, angle]).all() or min(width, height) <= 0:
        raise ValueError("crop box dimensions must be finite and positive, with a finite angle")
    c, s = np.cos(angle), np.sin(angle)
    x, y = xy
    return float(min(width / 2 - abs(c * x + s * y),
                     height / 2 - abs(-s * x + c * y)) - radius)


def add_box_flag(row: dict, center, radius, crop_box) -> None:
    """Attach a crop-edge diagnostic without changing the row's acceptance."""
    margin = box_margin_nm(center, radius, crop_box)
    row["box_margin_nm"] = margin
    row["box_edge"] = "yes" if margin < QC_BOX_MARGIN_NM else ""
    if row["box_edge"]:
        flags = str(row.get("flags") or "")
        row["flags"] = ", ".join(filter(None, (flags, "ring reaches the box edge")))


#: A score outlier lies this many robust standard deviations (scaled MADs)
#: below the median score of the accepted particles.
QC_SCORE_OUTLIER_MADS = 3.0
#: With fewer accepted particles that have a score, no outlier verdict is given.
QC_SCORE_OUTLIER_MIN_ROWS = 5


def mark_score_outliers(rows: list, key: str = "loo_score") -> dict:
    """Flag the accepted rows whose *key* score lies more than
    :data:`QC_SCORE_OUTLIER_MADS` scaled MADs (1.4826 × MAD) below the median of
    the accepted rows' finite scores. A flag only: acceptance is unchanged.

    Sets ``row["score_outlier"]`` ("yes" or "") on every row and appends
    "score outlier" to a flagged row's ``flags``. Returns the rule as applied:
    ``available``, and ``median``, ``mad``, ``threshold``, ``n`` -- or a
    ``reason`` when no verdict can be given (too few rows, no spread)."""
    for r in rows:
        r["score_outlier"] = ""
    vals = []
    for i, r in enumerate(rows):
        try:
            v = float(r.get(key))
        except (TypeError, ValueError):
            continue
        if r.get("accepted") and np.isfinite(v):
            vals.append((i, v))
    if len(vals) < QC_SCORE_OUTLIER_MIN_ROWS:
        return {"available": False, "n": len(vals),
                "reason": f"only {len(vals)} accepted particle(s) with a score; an outlier "
                          f"verdict needs at least {QC_SCORE_OUTLIER_MIN_ROWS}"}
    x = np.array([v for _i, v in vals])
    med = float(np.median(x))
    mad = 1.4826 * float(np.median(np.abs(x - med)))
    if not mad > 0:
        return {"available": False, "n": len(vals),
                "reason": "the accepted particles' scores do not vary"}
    threshold = med - QC_SCORE_OUTLIER_MADS * mad
    for i, v in vals:
        if v < threshold:
            rows[i]["score_outlier"] = "yes"
            flags = str(rows[i].get("flags") or "")
            rows[i]["flags"] = ", ".join(filter(None, (flags, "score outlier")))
    return {"available": True, "median": med, "mad": mad, "threshold": float(threshold),
            "n": len(vals), "key": key}
