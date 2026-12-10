"""Bounded native MINFLUX iteration projection, independent of viewer materialization."""
from __future__ import annotations

import math

import numpy as np

from minflux_viewer.core.dataset import AttrStore
from minflux_viewer.core.final_localization import final_rows, records_final_status
from minflux_viewer.core.loader_raw_access import _raw_loc_id


def project_records(records, fields, selector, valid_only, *, complete=True):
    """Select actual IDs before slicing components; missing IDs retain masked cells."""
    names = records.dtype.names or ()
    if "itr" not in names or not fields:
        return None
    iterations = records["itr"]
    nested = bool(iterations.dtype.names)
    if nested:
        if "itr" not in iterations.dtype.names:
            return None
        ids = iterations["itr"].astype(np.int64, copy=False)
        if ids.ndim != 2:
            return None
        data = records
        for field in fields:
            data = data[field]
        valid = np.asarray(records["vld"], dtype=bool) if "vld" in names else np.ones(len(records), bool)
        available = np.unique(ids[ids >= 0]).astype(int).tolist()
        if fields[0] != "itr" and not data.dtype.names:
            filtered = data[valid] if valid_only and selector != "raw" else data
            description = "valid records" if valid_only and selector != "raw" else "all records"
            return filtered, available, f"per-record field; {description}; iteration choice is not applicable"
        if data.dtype.names or data.shape[:2] != ids.shape:
            return None
        if selector == "raw":
            return data, available, "all rows / native slots including padding"
        data, ids = data[valid] if valid_only else data, ids[valid] if valid_only else ids
        nonnegative = ids >= 0
        if selector == "last":
            chosen = np.where(nonnegative, ids, -1).max(axis=1)
        elif selector == "first":
            chosen = np.where(nonnegative, ids, np.iinfo(np.int64).max).min(axis=1)
        else:
            chosen = np.full(len(ids), int(selector))
        matches = nonnegative & (ids == chosen[:, None])
        counts = matches.sum(axis=1)
        if np.any(counts > 1):
            raise ValueError("Duplicate actual iteration IDs in a native record; selection is ambiguous.")
        slots = matches.argmax(axis=1) if ids.shape[1] else np.zeros(len(ids), int)
        selected = data[np.arange(len(data)), slots] if ids.shape[1] else np.empty((len(data), *data.shape[2:]), dtype=data.dtype)
        mask = np.broadcast_to((counts == 0).reshape((-1,) + (1,) * (selected.ndim - 1)), selected.shape)
        data = np.ma.array(selected, mask=mask)
        missing = int(np.count_nonzero(counts == 0))
    else:
        if iterations.ndim != 1 or iterations.dtype.kind not in "iu":
            return None
        data = records
        for field in fields:
            data = data[field]
        if data.dtype.names:
            return None
        available = np.unique(iterations[iterations >= 0]).astype(int).tolist()
        if selector == "raw":
            return data, available, "all rows / native iterations including padding"
        raw = AttrStore({name: records[name] for name in ("itr", "tid") if name in names})
        groups = _raw_loc_id(raw)
        if groups is None:
            return data[:0], available, "empty native input"
        final = final_rows(iterations, records["vld"] if "vld" in names else None,
                           records["sta"] if "sta" in names else None,
                           records["fnl"] if "fnl" in names else None)
        wanted = np.unique(groups[final]) if valid_only else np.unique(groups[iterations >= 0])
        if not complete and not (valid_only and records_final_status(records["sta"] if "sta" in names else None, len(records))):
            boundaries = (list(dict(zip(records["tid"].tolist(), groups.tolist())).values())
                          if "tid" in names else groups[-1:])
            wanted = wanted[~np.isin(wanted, boundaries)]
        selected = np.ma.masked_all((len(wanted), *data.shape[1:]), dtype=data.dtype)
        missing = 0
        for row, group in enumerate(wanted):
            indices = np.flatnonzero((groups == group) & (iterations >= 0))
            if not len(indices):
                missing += 1
                continue
            target = (iterations[indices].max() if selector == "last" else iterations[indices].min()
                      if selector == "first" else int(selector))
            indices = indices[iterations[indices] == target]
            if len(indices) > 1:
                raise ValueError("Duplicate actual iteration IDs in a localization group.")
            if len(indices):
                selected[row] = data[indices[0]]
            else:
                missing += 1
        data = selected
    return data, available, f"actual iteration {selector}; {'valid localizations' if valid_only else 'all localization groups'}; {missing} missing"


def prepare_iteration_array(store, path, *, cached, rows, plot, selector, valid_only, check_cancelled):
    from minflux_viewer.utils import zarr2

    from .preview_limits import (
        MAX_BYTES,
        MAX_COLUMNS,
        MAX_PLOT_COLUMNS,
        MAX_PLOT_ROWS,
        MAX_ROWS,
        preview_slices,
    )

    if not path.startswith("mfx/"):
        return None
    source = cached if cached is not None else zarr2.open(store, mode="r")["mfx"]
    if not isinstance(source, (np.ndarray, zarr2.Array)):
        return None
    if len(source.shape) != 1 or "itr" not in (source.dtype.names or ()):
        return None
    fields = path.split("/")[1:]
    dtype = source.dtype
    original_shape = source.shape
    for field in fields:
        dtype = dtype.base.fields[field][0]
        original_shape = (*original_shape, *(dtype.shape or ()))
    if dtype.base.names:
        return None
    scan = min(source.shape[0], MAX_PLOT_ROWS, MAX_BYTES // max(1, source.dtype.itemsize))
    if not scan and source.shape[0]:
        raise ValueError("Native record exceeds the QC decode budget.")
    if check_cancelled is not None:
        check_cancelled()
    records = source[:scan] if cached is not None else source.read_region(
        (slice(0, scan),), max_decode_bytes=MAX_BYTES, max_chunks=2048, check_cancelled=check_cancelled)
    projected = project_records(records, fields, selector, valid_only, complete=scan == source.shape[0])
    if projected is None:
        return None
    data, available, description = projected
    limit = min(MAX_PLOT_ROWS if plot else MAX_ROWS, rows or MAX_ROWS)
    columns = MAX_PLOT_COLUMNS if plot else MAX_COLUMNS
    data = data[preview_slices(data.shape, limit, columns)]
    if plot:
        if data.dtype.kind not in "biuf":
            raise ValueError("Select a real numeric field to plot")
        data = np.ma.asarray(data).astype(float).filled(np.nan)
        data = data.reshape(len(data), math.prod(data.shape[1:]))
    if check_cancelled is not None:
        check_cancelled()
    return dict(data=data, shape=original_shape, iteration_ids=available,
                iteration_applied=not description.startswith("per-record field"),
                note=f"QC: {description}; {data.shape} from {original_shape}; examined {scan:,}/{source.shape[0]:,} source records (bounded). Native units; component order X/Y/Z for position vectors. Full data: Open/Export.")
