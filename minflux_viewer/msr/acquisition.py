"""Detached, complete dataset assembly shared by MSR opening and scripting."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .entry_identity import corrected_mbm_metadata, dataset_items, entry_title
from .viewer_import import build_viewer_dataset


def localization_bounds(mfx, check_cancelled=None):
    """Finite raw bounds in nm, scanning bounded chunks without a dataset copy."""
    names = mfx.dtype.names or ()
    if "loc" in names:
        coordinates = mfx["loc"]
    elif "itr" in names and "loc" in (mfx["itr"].dtype.names or ()):
        coordinates = mfx["itr"]["loc"]
    else:
        return None
    if coordinates.ndim == 3:
        coordinates = coordinates[:, -1]
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    for start in range(0, len(coordinates), 100_000):
        if check_cancelled is not None:
            check_cancelled()
        chunk = np.asarray(coordinates[start:start + 100_000], dtype=float)
        chunk = chunk[np.isfinite(chunk).all(axis=1)]
        if len(chunk):
            dims = min(chunk.shape[1], 3)
            low[:dims] = np.minimum(low[:dims], chunk[:, :dims].min(axis=0))
            high[:dims] = np.maximum(high[:dims], chunk[:, :dims].max(axis=0))
            if dims == 2:
                low[2] = high[2] = 0
    return (low * 1e9, high * 1e9) if np.isfinite(low).all() else None


def build_datasets(parsed, path, *, prefs=None, keys=None, log=None, progress=None):
    source = Path(path)
    entries = dataset_items(parsed)
    selected = None if keys is None else set(keys)
    result = []
    for ordinal, (key, entry) in enumerate(entries):
        if selected is not None and key not in selected:
            continue
        mfx = entry.get("_mfx")
        if mfx is None or not len(mfx):
            continue
        title = entry_title(parsed, key, entry)
        meta = corrected_mbm_metadata(entry, entry.get("_mbm_meta")) or {}
        messages = []
        job = dict(key=key, title=title, entry=entry, mfx=mfx, field_sel=None,
                   display_name=f"{source.name} | {title}", mbm_points=entry.get("_mbm"),
                   mbm_points_by_gri=meta.get("points_by_gri"), mbm_used=meta.get("used"),
                   transform=None)
        dataset = build_viewer_dataset(
            job, msr_path=source, prefs=prefs or {"data": {}}, logs=messages,
            progress=lambda fraction, n=ordinal: progress((n + fraction) / max(len(entries), 1))
            if progress is not None else None,
            overlay=None, n_datasets_total=len(entries))
        dataset.metadata["msr_image_series"] = [dict(item) for item in parsed.get("image_series") or []]
        result.append(dataset)
        if log is not None:
            for message in messages:
                log(message)
    return result
