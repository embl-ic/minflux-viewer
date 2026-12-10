"""Bounded preparation for inspection; never a scientific export/filter."""
from __future__ import annotations

import math

import numpy as np

from .preview_limits import (
    MAX_BYTES as MAX_BYTES,
)
from .preview_limits import (
    MAX_COLUMNS as MAX_COLUMNS,
)
from .preview_limits import (
    MAX_PLOT_COLUMNS as MAX_PLOT_COLUMNS,
)
from .preview_limits import (
    MAX_PLOT_ROWS as MAX_PLOT_ROWS,
)
from .preview_limits import (
    MAX_ROWS as MAX_ROWS,
)
from .preview_limits import (
    MAX_SELECTIONS as MAX_SELECTIONS,
)
from .preview_limits import (
    preview_slices as preview_slices,
)


def metadata_sample(data):
    """Bound widget construction, including giant strings and deep metadata."""
    budget = [4000, 1_000_000]
    limited = [False]

    def visit(value, depth=0):
        if budget[0] <= 0 or budget[1] <= 0 or depth >= 32:
            limited[0] = True
            return "… (preview limit; Copy JSON retains full metadata)"
        budget[0] -= 1
        if isinstance(value, str):
            size = min(4096, budget[1])
            budget[1] -= min(len(value), size)
            if len(value) > size:
                limited[0] = True
                return value[:size] + "… (preview limit)"
            return value
        if isinstance(value, (dict, list, tuple)):
            result = {} if isinstance(value, dict) else []
            items = value.items() if isinstance(value, dict) else enumerate(value)
            for key, child in items:
                if budget[0] <= 0 or budget[1] <= 0:
                    limited[0] = True
                    break
                if isinstance(result, dict):
                    key_text = str(key)
                    key_limit = min(4096, budget[1])
                    if len(key_text) > key_limit:
                        limited[0] = True
                    key_text = key_text[:key_limit]
                    budget[1] -= len(key_text)
                    result[key_text] = visit(child, depth + 1)
                else:
                    result.append(visit(child, depth + 1))
            return result
        if value is None or isinstance(value, (bool, int, float)):
            return value
        limited[0] = True
        return f"<{type(value).__name__}; Copy JSON for full value>"

    sampled = visit(data)
    return sampled, limited[0]


def prepare_array(store, path, *, cached=None, cached_path=None, rows=100, plot=False, check_cancelled=None,
                  iteration=None, valid_only=True):
    from minflux_viewer.utils import zarr2

    if iteration is not None and (cached is None or cached_path == "mfx"):
        from .iteration_preview import prepare_iteration_array
        prepared = prepare_iteration_array(store, path, cached=cached, rows=rows, plot=plot,
                                           selector=iteration, valid_only=valid_only, check_cancelled=check_cancelled)
        if prepared is not None:
            return prepared
    limit = min(MAX_PLOT_ROWS if plot else MAX_ROWS, rows or MAX_ROWS)
    columns = MAX_PLOT_COLUMNS if plot else MAX_COLUMNS
    if check_cancelled is not None:
        check_cancelled()
    if cached is not None:
        source, fields = cached, path[len(cached_path):].strip("/").split("/")
        fields = [field for field in fields if field]
        for field in fields:
            source = source[field]
        total_shape = source.shape
        if plot and source.dtype.names:
            raise ValueError("This is a structured record. Expand the node and select a numeric field to plot.")
        row_bytes = source.dtype.itemsize * math.prod(source.shape[1:])
        limit = min(limit, max(1, MAX_BYTES // max(1, row_bytes)))
        data = source[preview_slices(source.shape, limit, columns)] if source.ndim else source
    else:
        root = zarr2.open(store, mode="r")
        parts = path.split("/")
        for split in range(len(parts), 0, -1):
            parent = "/".join(parts[:split])
            if parent in root and isinstance(root[parent], zarr2.Array):
                source, fields = root[parent], parts[split:]
                break
        else:
            raise ValueError("Select an array or field, rather than a group")
        dtype = source.dtype
        for field in fields:
            dtype = dtype.base.fields[field][0]
        if plot and dtype.base.names:
            raise ValueError("This is a structured record. Expand the node and select a numeric field to plot.")
        total_shape = source.shape
        limit = min(limit, max(1, MAX_BYTES // max(1, source.dtype.itemsize)))
        data = source.read_region(preview_slices(source.shape, limit, columns),
                                  max_decode_bytes=MAX_BYTES, max_chunks=2048, check_cancelled=check_cancelled)
        for field in fields:
            data = data[field]
        data = data[preview_slices(data.shape, limit, columns)] if data.ndim else data
    if data.nbytes > MAX_BYTES:
        raise ValueError("Record exceeds the QC preview limit; expand it and select a smaller field.")
    if plot:
        if data.dtype.kind not in "biuf":
            raise ValueError("Select a real numeric field to plot")
        if data.ndim == 0:
            data = data.reshape(1, 1)
        elif data.ndim == 1:
            data = data.reshape(-1, 1)
        else:
            indices = list(np.ndindex(data.shape[1:]))[:columns] if math.prod(data.shape[1:]) <= columns else [
                np.unravel_index(i, data.shape[1:]) for i in range(columns)]
            data = np.column_stack([data[(slice(None),) + index] for index in indices])
    return {"data": data, "shape": total_shape, "note": f"QC preview: {data.shape} from {total_shape}; full data remain available through Open/Export."}
