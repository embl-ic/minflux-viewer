"""
minflux_viewer.core.particle_set
=================================
On-disk **particle set** format for the Particle Average plugin — a collection of
re-zeroed localization point clouds (one per detected object, e.g. an NPC),
pooled from one or many datasets, saved/loaded independently of the dataset and
ROI files.

Format: a single self-describing **HDF5** file (``.h5``). Localizations from all
particles are pooled into equal-length 1-D column datasets under
``/localizations`` (mirroring the app's ``AttrStore`` dict-of-arrays model), keyed
by a ``particle_id`` column; per-particle metadata lives under ``/particles``.

Two coordinate frames are stored (design rule 5 — raw / view kept separate):

* ``xnm / ynm / znm`` — the **authoritative** coordinates the averaging consumes:
  re-zeroed *display* nm (Z scaling factor + overlay/alignment transform + unit change + ROI
  re-zero all baked in). The loader uses these directly and never re-applies
  anything.
* ``loc_x / loc_y / loc_z`` — the **raw** canonical localization (float64, metres,
  Z *not* Z-scaling-baked), untouched; **provenance only**, never auto-corrected
  (avoids the baked-plus-recipe double-correction footgun).

Per-localization attributes (``efo``, ``cfr``, ``dcr``, ``eco``, …) are an open
set of extra columns; particles from different datasets are unioned (missing
columns filled with NaN). Pure / Qt-free / unit-testable.

**Observation identity** (version 2): ``source_row`` is each localization's row
in the dataset it was cropped from, and ``/particles/source_identity`` holds the
JSON identity of that dataset (raw-content fingerprint, Imspector dataset id,
acquisition date, file name, row count; see
:func:`~minflux_viewer.core.particle_extract.source_identity`). Together they say
whether two particles share observations, which a display name cannot. A
version-1 file has neither; its particles load with ``source_row=None`` and no
identity, and their overlap is unknown, not "none".
"""

from __future__ import annotations

import datetime as _dt
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

PARTICLE_SET_MARKER = "minflux_particle_set"
#: 2: ``source_row`` column + per-particle ``source_identity``. Version-1 files load.
PARTICLE_SET_VERSION = 2

#: column names that are stored explicitly, not as generic per-loc attributes.
_RESERVED_COLUMNS = {
    "particle_id", "xnm", "ynm", "znm",
    "loc_x", "loc_y", "loc_z", "tid", "unit_id", "source_row",
}


@dataclass
class ParticleData:
    """One particle — an independent, re-zeroed localization point cloud.

    ``points`` is the authoritative ``(M, 3)`` re-zeroed display-nm cloud the
    averaging operates on; ``loc`` is the optional raw ``(M, 3)`` metres cloud
    (provenance). ``attrs`` is an open dict of per-loc arrays (length ``M``).
    """

    points: np.ndarray                      # (M, 3) re-zeroed display nm
    tid: np.ndarray | None = None           # (M,) trace ids
    unit_id: np.ndarray | None = None       # (M,) sub-unit ids (0 = unassigned)
    loc: np.ndarray | None = None           # (M, 3) raw metres, or None
    attrs: dict[str, np.ndarray] = field(default_factory=dict)
    source: str = ""                        # source dataset name
    roi_name: str = ""                      # source ROI name
    meta: dict = field(default_factory=dict)  # rezero_offset, z_scaling_factor, z_scale, …
    #: (M,) row of each localization in the source dataset (observation identity;
    #: meaningful together with ``meta["source_identity"]``), or None when unknown.
    source_row: np.ndarray | None = None

    @property
    def n_locs(self) -> int:
        pts = np.asarray(self.points)
        return int(pts.shape[0]) if pts.ndim == 2 else 0


def _as_points3(points) -> np.ndarray:
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[0] == 0:
        return np.empty((0, 3), dtype=float)
    if pts.shape[1] == 2:
        pts = np.column_stack([pts, np.zeros(pts.shape[0])])
    return pts[:, :3]


def save_particle_set(
    path: str | Path,
    particles,
    *,
    content: str = "all",
    include_raw_loc: bool = True,
    coord_dtype=np.float32,
    raw_dtype=np.float64,
) -> Path:
    """Write *particles* (an iterable of :class:`ParticleData`) to an HDF5 file.

    ``content``: ``"all"`` writes raw loc (if available + ``include_raw_loc``)
    plus every per-loc attribute; ``"loc_tid"`` writes only the coordinates +
    ``tid`` + ``unit_id`` (smallest file). ``xnm/ynm/znm`` are always written.
    """
    import h5py

    if content not in ("all", "loc_tid"):
        raise ValueError(f"content must be 'all' or 'loc_tid', got {content!r}")
    particles = [p for p in particles]
    path = Path(path)
    K = len(particles)
    sizes = np.array([p.n_locs for p in particles], dtype=np.int64)
    N = int(sizes.sum())
    pid = np.repeat(np.arange(K, dtype=np.int32), sizes)

    def _stack(getter, width, fill=np.nan, dtype=float):
        """Pool a per-particle (M, width) field into one (N, width) array."""
        out = np.full((N, width), fill, dtype=dtype)
        off = 0
        for p in particles:
            m = p.n_locs
            v = getter(p)
            if v is not None:
                v = np.asarray(v, dtype=dtype)
                if v.ndim == 1:
                    v = v.reshape(-1, 1)
                out[off:off + m, : v.shape[1]] = v[:m, :width]
            off += m
        return out

    xyz = _stack(lambda p: _as_points3(p.points), 3, dtype=coord_dtype)

    want_raw = content == "all" and include_raw_loc and any(p.loc is not None for p in particles)
    raw = _stack(lambda p: p.loc, 3, dtype=raw_dtype) if want_raw else None

    has_tid = any(p.tid is not None for p in particles)
    tid = _stack(lambda p: p.tid, 1, dtype=np.float64).ravel() if has_tid else None
    has_unit = any(p.unit_id is not None for p in particles)
    unit = _stack(lambda p: p.unit_id, 1, fill=0, dtype=np.int32).ravel() if has_unit else None
    # Observation identity is written in both content modes: without it a reloaded
    # set could not be recognised as the same observations. -1 = unknown.
    has_rows = any(p.source_row is not None for p in particles)
    rows = _stack(lambda p: p.source_row, 1, fill=-1, dtype=np.int64).ravel() if has_rows else None

    attr_keys: list[str] = []
    if content == "all":
        attr_keys = sorted({k for p in particles for k in (p.attrs or {})} - _RESERVED_COLUMNS)

    str_dt = h5py.string_dtype(encoding="utf-8")
    comp = dict(compression="gzip", compression_opts=4, shuffle=True)

    def _meta_col(key, default=np.nan):
        return np.array([float(p.meta.get(key, default)) for p in particles], dtype=np.float64) \
            if K else np.empty(0)

    with h5py.File(path, "w") as f:
        f.attrs["format"] = PARTICLE_SET_MARKER
        f.attrs["version"] = PARTICLE_SET_VERSION
        f.attrs["units"] = "nm"
        f.attrs["coordinate_frame"] = "rezeroed_display"
        f.attrs["content"] = content
        f.attrs["n_particles"] = K
        f.attrs["created"] = _dt.datetime.now().isoformat(timespec="seconds")

        loc_g = f.create_group("localizations")
        loc_g.create_dataset("particle_id", data=pid, **comp)
        loc_g.create_dataset("xnm", data=xyz[:, 0], **comp)
        loc_g.create_dataset("ynm", data=xyz[:, 1], **comp)
        loc_g.create_dataset("znm", data=xyz[:, 2], **comp)
        if raw is not None:
            loc_g.create_dataset("loc_x", data=raw[:, 0], **comp)
            loc_g.create_dataset("loc_y", data=raw[:, 1], **comp)
            loc_g.create_dataset("loc_z", data=raw[:, 2], **comp)
        if tid is not None:
            loc_g.create_dataset("tid", data=tid, **comp)
        if unit is not None:
            loc_g.create_dataset("unit_id", data=unit, **comp)
        if rows is not None:
            loc_g.create_dataset("source_row", data=rows, **comp)
        for k in attr_keys:
            col = _stack(lambda p, _k=k: (p.attrs or {}).get(_k), 1, dtype=np.float64).ravel()
            loc_g.create_dataset(k, data=col, **comp)

        part_g = f.create_group("particles")
        part_g.create_dataset("particle_id", data=np.arange(K, dtype=np.int32))
        part_g.create_dataset("n_locs", data=sizes.astype(np.int64))
        part_g.create_dataset("source", data=np.array([p.source for p in particles], dtype=object), dtype=str_dt)
        part_g.create_dataset("roi_name", data=np.array([p.roi_name for p in particles], dtype=object), dtype=str_dt)
        part_g.create_dataset("source_version",
                              data=np.array([str(p.meta.get("source_version", "")) for p in particles], dtype=object),
                              dtype=str_dt)
        part_g.create_dataset("z_scaling_factor", data=_meta_col("z_scaling_factor", 1.0))
        part_g.create_dataset("z_scale", data=_meta_col("z_scale", 1.0))
        part_g.create_dataset("z_scaling_source", dtype=str_dt,
                              data=np.array([p.meta.get("z_scaling_source") or ""
                                             for p in particles], dtype=object))
        part_g.create_dataset("crop_box", dtype=str_dt,
                              data=np.array([json.dumps(p.meta.get("crop_box"))
                                             for p in particles], dtype=object))
        part_g.create_dataset("source_num_dim", data=np.array([
            np.nan if p.meta.get("source_num_dim") is None else p.meta["source_num_dim"]
            for p in particles], dtype=float))
        rezero = np.full((K, 3), np.nan, dtype=np.float64)
        tform = np.tile(np.eye(4, dtype=np.float64), (max(K, 1), 1, 1))[:K]
        for i, p in enumerate(particles):
            ro = p.meta.get("rezero_offset")
            if ro is not None:
                rezero[i, :len(ro)] = np.asarray(ro, dtype=float)[:3]
            tf = p.meta.get("transform_4x4")
            if tf is not None:
                tform[i] = np.asarray(tf, dtype=float).reshape(4, 4)
        part_g.create_dataset("rezero_offset", data=rezero)
        part_g.create_dataset("transform_4x4", data=tform)
        part_g.create_dataset(
            "source_identity", dtype=str_dt,
            data=np.array([json.dumps(p.meta.get("source_identity") or {}, sort_keys=True)
                           for p in particles], dtype=object))
    return path


def load_particle_set(path: str | Path) -> list[ParticleData]:
    """Read an HDF5 particle set written by :func:`save_particle_set`."""
    import h5py

    path = Path(path)
    with h5py.File(path, "r") as f:
        if f.attrs.get("format") != PARTICLE_SET_MARKER:
            raise ValueError(f"'{path.name}' is not a {PARTICLE_SET_MARKER} file.")
        K = int(f.attrs.get("n_particles", 0))
        loc = f["localizations"]
        pid = np.asarray(loc["particle_id"][:])
        xyz = np.column_stack([loc["xnm"][:], loc["ynm"][:], loc["znm"][:]]).astype(float)
        has_raw = all(c in loc for c in ("loc_x", "loc_y", "loc_z"))
        raw = np.column_stack([loc["loc_x"][:], loc["loc_y"][:], loc["loc_z"][:]]).astype(float) \
            if has_raw else None
        tid = np.asarray(loc["tid"][:]) if "tid" in loc else None
        unit = np.asarray(loc["unit_id"][:]) if "unit_id" in loc else None
        rows = np.asarray(loc["source_row"][:], dtype=np.int64) if "source_row" in loc else None
        attr_keys = [k for k in loc.keys() if k not in _RESERVED_COLUMNS]
        attr_all = {k: np.asarray(loc[k][:]) for k in attr_keys}

        part = f["particles"]
        sources = _str_list(part["source"][:]) if "source" in part else [""] * K
        roi_names = _str_list(part["roi_name"][:]) if "roi_name" in part else [""] * K
        src_ver = _str_list(part["source_version"][:]) if "source_version" in part else [""] * K
        z_scaling_factor = np.asarray(part["z_scaling_factor"][:]) if "z_scaling_factor" in part else np.ones(K)
        z_scale = np.asarray(part["z_scale"][:]) if "z_scale" in part else np.ones(K)
        rezero = np.asarray(part["rezero_offset"][:]) if "rezero_offset" in part else None
        tform = np.asarray(part["transform_4x4"][:]) if "transform_4x4" in part else None
        idents = _str_list(part["source_identity"][:]) if "source_identity" in part else [""] * K
        z_sources = _str_list(part["z_scaling_source"][:]) if "z_scaling_source" in part else [""] * K
        crop_boxes = _str_list(part["crop_box"][:]) if "crop_box" in part else ["null"] * K
        source_dims = np.asarray(part["source_num_dim"][:]) if "source_num_dim" in part else np.full(K, np.nan)

    out: list[ParticleData] = []
    for i in range(K):
        m = pid == i
        p_tid = None
        if tid is not None:
            seg = tid[m]
            p_tid = None if seg.size and np.all(np.isnan(seg)) else seg
        p_rows = None
        if rows is not None:
            seg_rows = rows[m]
            p_rows = None if (seg_rows.size == 0 or np.any(seg_rows < 0)) else seg_rows
        meta = {
            "z_scaling_factor": float(z_scaling_factor[i]) if i < len(z_scaling_factor) else 1.0,
            "z_scale": float(z_scale[i]) if i < len(z_scale) else 1.0,
            "source_version": src_ver[i] if i < len(src_ver) else "",
            "z_scaling_source": z_sources[i] or None,
            "crop_box": _crop_box_from_json(crop_boxes[i]),
            "source_num_dim": int(source_dims[i]) if np.isfinite(source_dims[i]) else None,
        }
        if rezero is not None and i < len(rezero):
            meta["rezero_offset"] = rezero[i].tolist()
        if tform is not None and i < len(tform):
            meta["transform_4x4"] = tform[i]
        ident = _identity_from_json(idents[i] if i < len(idents) else "")
        if ident:
            meta["source_identity"] = ident
        out.append(ParticleData(
            points=xyz[m],
            tid=p_tid,
            unit_id=(unit[m] if unit is not None else None),
            loc=(raw[m] if raw is not None else None),
            attrs={k: v[m] for k, v in attr_all.items()},
            source=sources[i] if i < len(sources) else "",
            roi_name=roi_names[i] if i < len(roi_names) else "",
            meta=meta,
            source_row=p_rows,
        ))
    return out


def _crop_box_from_json(text: str) -> dict | None:
    """Optional crop geometry; malformed recorded geometry is a format error."""
    value = json.loads(text)
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("crop_box must be a JSON object or null")
    box = {key: float(value[key]) for key in ("width_nm", "height_nm", "angle_deg")}
    if not np.isfinite(list(box.values())).all() or min(box["width_nm"], box["height_nm"]) <= 0:
        raise ValueError("crop_box must have positive finite dimensions and a finite angle")
    return box


def _identity_from_json(text: str) -> dict:
    """A stored source identity, or {} when absent. A malformed entry is a
    format error, not an unknown identity, so it is not swallowed."""
    if not text:
        return {}
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError(f"source_identity must be a JSON object, got {type(value).__name__}")
    return value


def _str_list(arr) -> list[str]:
    return [s.decode("utf-8") if isinstance(s, bytes) else str(s) for s in arr]


def is_particle_set_file(path: str | Path) -> bool:
    """True if *path* is an HDF5 file tagged as a minflux particle set."""
    try:
        import h5py
        with h5py.File(Path(path), "r") as f:
            return f.attrs.get("format") == PARTICLE_SET_MARKER
    except (OSError, TypeError, ValueError):
        return False
