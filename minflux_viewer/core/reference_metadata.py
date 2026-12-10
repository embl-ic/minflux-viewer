"""Portable reference-bead measurements in a dataset's processing sidecar."""
from __future__ import annotations

import numpy as np


def reference_metadata(ds) -> dict:
    component = getattr(ds, "mbm", None)
    points = component.attrs.get("points") if component is not None else None
    if points is None:
        points = ds.metadata.get("mbm_points")
    if points is None:
        return {}
    points = np.asarray(points)
    if points.ndim != 1 or not points.dtype.names:
        raise ValueError("Reference beads must be a one-dimensional structured table.")
    return {
        "schema": 1,
        "dtype": points.dtype.descr,
        "columns": {name: points[name] for name in points.dtype.names},
        "metadata": {key: ds.metadata[key] for key in (
            "mbm_points_by_gri", "mbm_used", "native_zarr_mbm_attrs",
            "native_zarr_mbm_points_attrs") if key in ds.metadata},
        "roles": dict(getattr(component, "roles", {})),
        "field_metadata": dict(getattr(component, "meta", {})),
    }


def restore_reference_metadata(ds, recipe: dict, applied: list[str]) -> None:
    from .dataset import AttributeComponent
    from .metadata_match import acquisition_record_match

    block = recipe.get("reference_beads")
    if not isinstance(block, dict) or ds.mbm is not None:
        return
    record = (recipe.get("native_acquisition") or {}).get("mfx_attrs") or {}
    match = acquisition_record_match(recipe, ds, record)
    if not match.accepted:
        applied.append(f"[!] reference beads NOT restored - {match.reason}")
        return
    if block.get("schema") != 1:
        raise ValueError("Unsupported reference-bead sidecar schema.")
    fields = [tuple(field[:2]) + ((tuple(field[2]),) if len(field) == 3 else ())
              for field in block["dtype"]]
    dtype = np.dtype(fields)
    names = dtype.names
    if not names or dtype.hasobject:
        raise ValueError("Reference-bead sidecars cannot contain object data.")
    columns = block["columns"]
    counts = {len(columns[name]) for name in names}
    if len(counts) != 1:
        raise ValueError("Reference-bead columns have inconsistent row counts.")
    points = np.empty(counts.pop(), dtype=dtype)
    for name in names:
        points[name] = np.asarray(columns[name], dtype=dtype[name].base)
    ds.mbm = AttributeComponent({"points": points}, roles=dict(block.get("roles") or {}),
                                meta=dict(block.get("field_metadata") or {}))
    ds.metadata["mbm_points"] = points
    for key in ("mbm_points_by_gri", "mbm_used", "native_zarr_mbm_attrs",
                "native_zarr_mbm_points_attrs"):
        if key in (block.get("metadata") or {}):
            ds.metadata[key] = block["metadata"][key]
    applied.append(f"reference beads ({match.reason})")
