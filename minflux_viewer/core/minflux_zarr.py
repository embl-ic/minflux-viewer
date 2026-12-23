"""Self-contained MINFLUX Viewer dataset stores using physical Zarr v2.

The store is an application schema, not an unmarked collection of flat columns.
Raw acquisition facts, native MFX/MBM/search metadata, derived arrays and live
viewer state occupy separate groups so a saved dataset can be reopened without a
JSON sidecar or the original ``.msr`` file.
"""

from __future__ import annotations

import base64
import dataclasses
import hashlib
import json
import os
import shutil
import time
import uuid
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np

from .file_transactions import (
    DirectoryPin,
    StagingDirectory,
    discard_directory,
    install_directory,
    move_aside,
    pin_directory,
    publish_new,
    replace_file,
    retire_directory,
)

FORMAT_ID = "org.minflux-viewer.dataset"
SCHEMA_VERSION = "1.0.0"
PROJECT_FORMAT_ID = "org.minflux-viewer.project"
PROJECT_SCHEMA_VERSION = "1.0.0"
FORMAT_ATTR = "_minflux_viewer_format"
SCHEMA_ATTR = "_minflux_viewer_schema_version"
CREATED_ATTR = "_minflux_viewer_created"
APP_VERSION_ATTR = "_minflux_viewer_app_version"
COMPONENT_ATTR = "_minflux_viewer_component"
LAYOUT_ATTR = "_minflux_viewer_layout"
ROLES_ATTR = "_minflux_viewer_roles"
FIELD_META_ATTR = "_minflux_viewer_field_metadata"
PAYLOAD_ATTR = "_minflux_viewer_payload"
RAW_FINGERPRINT_ATTR = "_minflux_viewer_raw_sha256"
#: One id per save, on every ``viewer`` group that save wrote and on each of
#: their payload groups. It lives only in processing state, never in the
#: raw-fingerprinted attributes.
GENERATION_ATTR = "_minflux_viewer_generation"
#: The previous ``viewer`` group while a processing-only update runs.
_VIEWER_BACKUP_PREFIX = ".viewer.backup-"
#: A group being removed: a completed update's backup or a rolled-back install.
_VIEWER_DISCARD_PREFIX = ".viewer.discard-"
#: A note an update that could not be completed or undone leaves in the store.
_UNRESOLVED_PREFIX = ".viewer.unresolved-"
#: Waits before reading a store again that changed while it was being read.
_READ_RETRY_DELAYS = (0.05, 0.2, 0.5)

_RESERVED_ATTRS = {
    FORMAT_ATTR,
    SCHEMA_ATTR,
    CREATED_ATTR,
    APP_VERSION_ATTR,
    COMPONENT_ATTR,
    LAYOUT_ATTR,
    ROLES_ATTR,
    FIELD_META_ATTR,
    PAYLOAD_ATTR,
    RAW_FINGERPRINT_ATTR,
}

_NATIVE_METADATA_KEYS = {
    "native_zarr_root_attrs",
    "native_zarr_mfx_attrs",
    "native_zarr_mbm_attrs",
    "native_zarr_mbm_points_attrs",
    "native_zarr_search_attrs",
    "native_zarr_search_points_attrs",
}
_COMPONENT_ARRAY_METADATA_KEYS = {"mbm_points", "search_points"}
_ARRAY_REF = "__minflux_viewer_array__"
_BYTES_REF = "__minflux_viewer_bytes__"
_FLOAT_REF = "__minflux_viewer_float__"
_DATETIME_REF = "__minflux_viewer_datetime__"


class MinfluxZarrError(ValueError):
    """Raised when a store is not a supported MINFLUX Viewer Zarr dataset."""


class _ReadRaced(MinfluxZarrError):
    """What one read saw does not belong to a single save."""


class _ReadCheck:
    """The save every processing group of one read must belong to.

    The first generation seen (a project's manifest group, or a dataset's
    ``viewer``) sets it; any ``viewer`` group read later that carries another
    raises _ReadRaced, and so does a payload group marked with another. A
    payload group without a mark (written before marks existed, or added by
    another program) is accepted. Stores written before generations existed
    carry none at all.
    """

    _UNSET = object()

    def __init__(self) -> None:
        self.expected: Any = self._UNSET

    def see(self, value: Any, where: str) -> None:
        if self.expected is self._UNSET:
            self.expected = value
        elif value != self.expected:
            raise _ReadRaced(
                f"{where} belongs to save {value!r}, the rest to {self.expected!r}")

    def see_part(self, value: Any, where: str) -> None:
        """A payload group's mark, if it has one."""
        if value is not None:
            self.see(value, where)


@dataclasses.dataclass
class LoadedMinfluxZarrProject:
    """One reopened Zarr acquisition bundle (one or more datasets)."""

    datasets: list
    manifest: dict
    roi_records: list[dict]
    images: list[dict]
    path: Path


def _zarr_modules():
    try:
        import zarr
        from numcodecs import Blosc
    except ImportError:
        raise ImportError(
            "MINFLUX Viewer Zarr save/load requires zarr 2.x and numcodecs."
        ) from None
    major = int(str(getattr(zarr, "__version__", "0")).split(".", 1)[0])
    if major != 2:
        raise ImportError(
            "The MINFLUX Viewer dataset writer currently requires zarr 2.x; "
            f"found zarr {getattr(zarr, '__version__', 'unknown')}."
        )
    return zarr, Blosc


def _plain_json(value: Any, *, path: str = "value") -> Any:
    """Convert a small metadata value into strict JSON-compatible objects."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if np.isfinite(value):
            return value
        return {_FLOAT_REF: "nan" if np.isnan(value) else ("inf" if value > 0 else "-inf")}
    if isinstance(value, np.generic):
        return _plain_json(value.item(), path=path)
    if isinstance(value, np.ndarray):
        return _plain_json(value.tolist(), path=path)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (datetime, date)):
        return {_DATETIME_REF: value.isoformat()}
    if isinstance(value, bytes):
        return {_BYTES_REF: base64.b64encode(value).decode("ascii")}
    if dataclasses.is_dataclass(value):
        return _plain_json(dataclasses.asdict(value), path=path)
    if isinstance(value, dict):
        return {
            str(key): _plain_json(item, path=f"{path}.{key}")
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple, set)):
        return [_plain_json(item, path=f"{path}[]") for item in value]
    raise TypeError(f"{path} contains unsupported metadata type {type(value).__name__}.")


def _restore_plain_json(value: Any) -> Any:
    if isinstance(value, list):
        return [_restore_plain_json(item) for item in value]
    if not isinstance(value, dict):
        return value
    if set(value) == {_FLOAT_REF}:
        return {"nan": np.nan, "inf": np.inf, "-inf": -np.inf}[value[_FLOAT_REF]]
    if set(value) == {_BYTES_REF}:
        return base64.b64decode(value[_BYTES_REF])
    if set(value) == {_DATETIME_REF}:
        return value[_DATETIME_REF]
    return {str(key): _restore_plain_json(item) for key, item in value.items()}


def _chunks_for(array: np.ndarray) -> tuple[int, ...]:
    if array.ndim == 0:
        return (1,)
    tail = int(np.prod(array.shape[1:], dtype=np.int64)) if array.ndim > 1 else 1
    row_bytes = max(1, int(array.dtype.itemsize) * max(1, tail))
    first = max(1, min(int(array.shape[0]) if array.shape[0] else 1, (1 << 20) // row_bytes))
    return (first, *array.shape[1:])


#: Blosc codec for every chunk this application writes.
#:
#: **zstd, not lz4.** Measured over the whole ``mfx`` group of a real
#: 20,627,153-row acquisition (25 arrays, 2.08 GB raw): lz4 gives 224.6 MB in
#: 1.3 s and zstd 189.0 MB in 6.7 s — **16% smaller for 5.4 s more on save**,
#: and it *decodes* 0.3 s faster, so opening a store is if anything quicker.
#:
#: ``blosc`` with ``cname: zstd`` is a **core codec of the Zarr v3 spec** (as is
#: lz4), so this stays portable to zarr v3 / OME-NGFF.
#:
#: ⚠ A ``Delta`` filter looks far better still (``tim`` 79.8 -> 48.1 MB) and must
#: **not** be used on the coordinate arrays: 94% of raw rows are invalid probes
#: whose ``loc_*`` is NaN, and Delta's ``cumsum`` propagates NaN forward — one
#: measured chunk of ``loc_x`` went from 107,959 NaN in to 131,071 NaN out,
#: destroying every real coordinate after the first NaN. It also introduced a
#: 3.3e-24 error on ``loc_z`` even ignoring NaN, and ``delta`` is a numcodecs
#: extension rather than a Zarr v3 core codec.
CHUNK_CODEC = "zstd"
CHUNK_CLEVEL = 5


def _write_array(group, name: str, value: Any) -> None:
    _zarr, Blosc = _zarr_modules()
    array = np.asarray(value)
    if array.dtype.hasobject:
        raise TypeError(f"Zarr array '{name}' has object dtype, which is not portable.")
    if array.ndim == 0:
        array = array.reshape(1)
    compressor = Blosc(cname=CHUNK_CODEC, clevel=CHUNK_CLEVEL, shuffle=Blosc.SHUFFLE)
    group.create_dataset(
        str(name), data=array, chunks=_chunks_for(array), compressor=compressor,
        overwrite=True,
    )


def _copy_native_attrs(node, values: dict | None) -> None:
    for key, value in dict(values or {}).items():
        key = str(key)
        if key in _RESERVED_ATTRS:
            continue
        node.attrs[key] = _plain_json(value, path=f"native attribute {key!r}")


def _native_attrs(node) -> dict:
    return {
        str(key): _restore_plain_json(value)
        for key, value in node.attrs.asdict().items()
        if str(key) not in _RESERVED_ATTRS
    }


def _encode_payload(value: Any, arrays_group, counter: list[int], *, path: str) -> Any:
    if isinstance(value, np.ndarray):
        key = f"a{counter[0]:06d}"
        counter[0] += 1
        _write_array(arrays_group, key, value)
        return {_ARRAY_REF: key}
    if isinstance(value, np.generic):
        return _encode_payload(value.item(), arrays_group, counter, path=path)
    if dataclasses.is_dataclass(value):
        value = dataclasses.asdict(value)
    if isinstance(value, dict):
        return {
            str(key): _encode_payload(item, arrays_group, counter, path=f"{path}.{key}")
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple, set)):
        return [
            _encode_payload(item, arrays_group, counter, path=f"{path}[]")
            for item in value
        ]
    return _plain_json(value, path=path)


def _decode_payload(value: Any, arrays_group) -> Any:
    if isinstance(value, list):
        return [_decode_payload(item, arrays_group) for item in value]
    if not isinstance(value, dict):
        return value
    if set(value) == {_ARRAY_REF}:
        key = str(value[_ARRAY_REF])
        if key not in arrays_group:
            raise MinfluxZarrError(f"Processing payload references missing array '{key}'.")
        return np.asarray(arrays_group[key][:])
    restored = _restore_plain_json(value)
    if restored is not value and not isinstance(restored, dict):
        return restored
    return {str(key): _decode_payload(item, arrays_group) for key, item in value.items()}


def _tagged(attrs: dict, generation: str | None) -> dict:
    if generation is not None:
        attrs[GENERATION_ATTR] = generation
    return attrs


def _fresh_attrs(node) -> dict:
    """A group's attributes as stored now; zarr caches them per group object."""
    key = f"{node.path}/.zattrs" if node.path else ".zattrs"
    try:
        value = json.loads(node.store[key])
    except KeyError:
        return {}
    return value if isinstance(value, dict) else {}


def _write_payload(parent, name: str, payload: Any, generation: str | None = None) -> None:
    group = parent.require_group(name)
    arrays = group.require_group("arrays")
    group.attrs.update(_tagged(
        {PAYLOAD_ATTR: _encode_payload(payload, arrays, [0], path=name)}, generation))


def _read_payload(parent, name: str, default: Any, check: _ReadCheck | None = None) -> Any:
    """Decode one payload group; with *check*, it must belong to that save
    when its attributes are read and again once its arrays are."""
    if name not in parent:
        return default
    group = parent[name]
    if check is None:
        payload = group.attrs.get(PAYLOAD_ATTR, default)
    else:
        attrs = _fresh_attrs(group)
        check.see_part(attrs.get(GENERATION_ATTR), group.path)
        payload = attrs.get(PAYLOAD_ATTR, default)
    arrays = group["arrays"] if "arrays" in group else {}
    value = _decode_payload(payload, arrays)
    if check is not None:
        check.see_part(_fresh_attrs(group).get(GENERATION_ATTR), group.path)
    return value


def _write_attr_store(parent, name: str, store, generation: str | None = None) -> None:
    group = parent.require_group(name)
    mapping: dict[str, str] = {}
    for index, (key, value) in enumerate(store.items() if store is not None else []):
        node = f"a{index:06d}"
        _write_array(group, node, value)
        mapping[node] = str(key)
    group.attrs.update(_tagged({"names": mapping}, generation))


def _read_attr_store(parent, name: str,
                     check: _ReadCheck | None = None) -> dict[str, np.ndarray]:
    if name not in parent:
        return {}
    group = parent[name]
    attrs = _fresh_attrs(group) if check is not None else group.attrs.asdict()
    if check is not None:
        check.see_part(attrs.get(GENERATION_ATTR), group.path)
    mapping = dict(attrs.get("names", {}))
    values = {
        str(original): np.asarray(group[node][:])
        for node, original in mapping.items()
        if node in group
    }
    if check is not None:
        check.see_part(_fresh_attrs(group).get(GENERATION_ATTR), group.path)
    return values


def capture_native_zarr_metadata(ds, store) -> None:
    """Attach native MFXDTA attributes/search data to a loaded dataset.

    The MSR reader calls this while its in-memory source store is available.
    The copied values are small; the multi-hundred-megabyte source store itself
    is deliberately not retained on the dataset.
    """
    if store is None:
        return
    from ..utils import zarr2
    from ..utils.zarr2 import read_zarr_attrs

    archive = zarr2.open(store, mode="r")
    ds.metadata["native_zarr_root_attrs"] = read_zarr_attrs(store, "")
    ds.metadata["native_zarr_mfx_attrs"] = read_zarr_attrs(store, "mfx")
    _restore_acquisition_facts(ds)
    mbm_path = "grd/mbm" if "grd/mbm" in archive else ("mbm" if "mbm" in archive else None)
    if mbm_path:
        ds.metadata["native_zarr_mbm_attrs"] = read_zarr_attrs(store, mbm_path)
    if "grd/mbm/points" in archive:
        ds.metadata["native_zarr_mbm_points_attrs"] = read_zarr_attrs(
            store, "grd/mbm/points"
        )
        names = ds.metadata["native_zarr_mbm_points_attrs"].get("points_by_gri")
        if names is not None and "mbm_points_by_gri" not in ds.metadata:
            ds.metadata["mbm_points_by_gri"] = names
    # Modern acquisition controls live beside grd, while older files put
    # the used set on grd/mbm. Effective working selections already on the
    # dataset take precedence over both native locations.
    controls = read_zarr_attrs(store, "mbm") if "mbm" in archive else {}
    used = controls.get("used", ds.metadata.get("native_zarr_mbm_attrs", {}).get("used"))
    if used is not None and "mbm_used" not in ds.metadata:
        ds.metadata["mbm_used"] = used
    if "grd/search_0" in archive:
        ds.metadata["native_zarr_search_attrs"] = read_zarr_attrs(store, "grd/search_0")
    if "grd/search_0/points" in archive:
        ds.metadata["search_points"] = np.asarray(archive["grd/search_0/points"][:])
        ds.metadata["native_zarr_search_points_attrs"] = read_zarr_attrs(
            store, "grd/search_0/points"
        )


def _restore_acquisition_facts(ds) -> None:
    """Recover intrinsic facts from the stored native MFX record."""
    from .acquisition_time import (
        acquisition_date_from_zattrs,
        span_seconds_from_tim,
        stamp_acquisition,
    )
    from .mfx_sequence import extract_sequence_from_zattrs

    attrs = ds.metadata.get("native_zarr_mfx_attrs") or {}
    if not ds.metadata.get("msr_dataset_did") and attrs.get("did"):
        ds.metadata["msr_dataset_did"] = str(attrs["did"])
    if not ds.metadata.get("acquisition_date"):
        when = acquisition_date_from_zattrs(attrs)
        if when:
            span = ds.metadata.get("acquisition_span_s")
            if span is None:
                span = span_seconds_from_tim(ds.mfx_raw.get("tim"))
            stamp_acquisition(ds.metadata, when, span)
    if not ds.metadata.get("mfx_sequence"):
        sequence = extract_sequence_from_zattrs(attrs)
        if sequence:
            ds.metadata["mfx_sequence"] = sequence


def _writer_info(ds) -> dict:
    cali = getattr(ds, "cali", None)
    channel = getattr(ds, "channel", None)
    file_info = getattr(ds, "file", None)
    return {
        "dataset_name": str(getattr(ds, "name", "dataset")),
        "file": {
            "name": str(getattr(file_info, "name", "") or ""),
            "folder": str(getattr(file_info, "folder", "") or ""),
            "datetime": str(getattr(file_info, "datetime", "") or ""),
            "recent_path": getattr(file_info, "recent_path", None),
        },
        "calibration": {
            "z_scaling_factor": float(getattr(cali, "z_scaling_factor", 1.0)),
            "pixel_size_nm": float(getattr(cali, "pixel_size", 4.0)),
            "loc_precision_nm": np.asarray(
                getattr(cali, "loc_precision", np.zeros(3)), dtype=float
            ),
        },
        "channel": {
            "num_channels": int(getattr(channel, "num_channels", 1)),
            "cut1": float(getattr(channel, "cut1", 0.5)),
            "cut2": float(getattr(channel, "cut2", 1.0)),
            "do_trace": bool(getattr(channel, "do_trace", False)),
            "keep_ch3": bool(getattr(channel, "keep_ch3", False)),
        },
    }


def _raw_native_attrs(values: dict | None) -> dict:
    return {
        str(key): value
        for key, value in dict(values or {}).items()
        if str(key) not in _RESERVED_ATTRS
    }


def _digest_json(hasher, label: str, value: Any) -> None:
    hasher.update(label.encode("utf-8"))
    encoded = json.dumps(
        _plain_json(value, path=label),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    hasher.update(len(encoded).to_bytes(8, "little"))
    hasher.update(encoded)


def _digest_array(hasher, label: str, value: Any) -> None:
    array = np.asarray(value)
    _digest_json(
        hasher,
        f"{label}.layout",
        {
            "shape": list(array.shape),
            "dtype": array.dtype.descr if array.dtype.fields else array.dtype.str,
        },
    )
    contiguous = np.ascontiguousarray(array)
    hasher.update(memoryview(contiguous).cast("B"))


def _mbm_points(ds):
    """The MBM points array of *ds*, or ``None``.

    ``dataset.mbm`` is normally an :class:`AttributeComponent` holding a
    ``points`` array, but a caller may reasonably have assigned the structured
    points array itself. Both carry the same fact, so both are accepted; a
    component-shaped object that is neither is an error worth naming rather than
    letting an ``AttributeError`` surface from inside a hash.
    """
    component = getattr(ds, "mbm", None)
    if component is None:
        return None
    attrs = getattr(component, "attrs", None)
    if attrs is not None:
        return attrs.get("points")
    if isinstance(component, np.ndarray):
        return component
    raise MinfluxZarrError(
        "dataset.mbm must be an AttributeComponent holding 'points', or the "
        f"points array itself; got {type(component).__name__}.")


def _raw_digest(parts) -> str:
    """Hash an ordered sequence of ``(kind, label, value)`` digest inputs.

    Both the in-memory and the on-disk fingerprint go through this one routine,
    so the two can never drift apart in ordering or encoding.
    """
    hasher = hashlib.sha256()
    hasher.update(b"minflux-viewer-canonical-raw-v1\0")
    for kind, label, value in parts:
        if kind == "json":
            _digest_json(hasher, label, value)
        else:
            _digest_array(hasher, label, value)
    return hasher.hexdigest()


def _raw_parts(
    columns,
    *,
    root_attrs,
    mfx_attrs,
    mfx_roles,
    mfx_meta,
    mbm_points=None,
    mbm_attrs=None,
    mbm_point_attrs=None,
    mbm_roles=None,
    mbm_meta=None,
    search_points=None,
    search_attrs=None,
    search_point_attrs=None,
):
    """The canonical raw digest inputs, in the one order that defines them."""
    parts = [("json", "mfx.keys", sorted(columns))]
    parts += [("array", f"mfx.{key}", columns[key]) for key in sorted(columns)]
    parts.append(("json", "root.attrs", _raw_native_attrs(root_attrs)))
    parts.append(("json", "mfx.attrs", _raw_native_attrs(mfx_attrs)))
    parts.append(("json", "mfx.roles", mfx_roles or {}))
    parts.append(("json", "mfx.field_metadata", mfx_meta or {}))

    parts.append(("json", "mbm.present", mbm_points is not None))
    if mbm_points is not None:
        parts.append(("array", "mbm.points", mbm_points))
        parts.append(("json", "mbm.attrs", mbm_attrs or {}))
        parts.append(("json", "mbm.points.attrs", mbm_point_attrs or {}))
        parts.append(("json", "mbm.roles", mbm_roles or {}))
        parts.append(("json", "mbm.field_metadata", mbm_meta or {}))

    parts.append(("json", "search.present", search_points is not None))
    if search_points is not None:
        parts.append(("array", "search.points", search_points))
        parts.append(("json", "search.attrs", _raw_native_attrs(search_attrs)))
        parts.append(
            ("json", "search.points.attrs", _raw_native_attrs(search_point_attrs))
        )
    return parts


def _dataset_raw_fingerprint(ds, *, columns=None) -> str:
    """Digest exactly the canonical/native components the writer owns as raw."""
    from .save import dataset_to_mfx_columns

    if columns is None:
        columns = dataset_to_mfx_columns(ds)

    points = _mbm_points(ds)
    if points is None:
        points = ds.metadata.get("mbm_points")
    mbm_attrs = mbm_point_attrs = None
    if points is not None:
        mbm_attrs = _raw_native_attrs(ds.metadata.get("native_zarr_mbm_attrs"))
        if ds.metadata.get("mbm_used") is not None:
            mbm_attrs["used"] = ds.metadata["mbm_used"]
        mbm_point_attrs = _raw_native_attrs(
            ds.metadata.get("native_zarr_mbm_points_attrs"))
        if ds.metadata.get("mbm_points_by_gri") is not None:
            mbm_point_attrs["points_by_gri"] = ds.metadata["mbm_points_by_gri"]

    return _raw_digest(_raw_parts(
        columns,
        root_attrs=ds.metadata.get("native_zarr_root_attrs"),
        mfx_attrs=ds.metadata.get("native_zarr_mfx_attrs"),
        mfx_roles=getattr(ds.mfx, "roles", {}),
        mfx_meta=getattr(ds.mfx, "meta", {}),
        mbm_points=points,
        mbm_attrs=mbm_attrs,
        mbm_point_attrs=mbm_point_attrs,
        mbm_roles=getattr(getattr(ds, "mbm", None), "roles", {}),
        mbm_meta=getattr(getattr(ds, "mbm", None), "meta", {}),
        search_points=ds.metadata.get("search_points"),
        search_attrs=ds.metadata.get("native_zarr_search_attrs"),
        search_point_attrs=ds.metadata.get("native_zarr_search_points_attrs"),
    ))


def _store_raw_fingerprint(root) -> str:
    """Digest a store's raw components by reading it, not by loading a dataset.

    Same guarantee as :func:`_dataset_raw_fingerprint` — it hashes the stored
    arrays and native attributes themselves, so an externally rewritten raw
    chunk is still detected — but it skips building a full ``MinfluxDataset``
    (property computation, derived attributes and all), which dominated the
    cost of a processing-only update on a large acquisition.
    """
    mfx_group = root["mfx"]
    columns = {str(key): np.asarray(mfx_group[key][:]) for key in mfx_group.array_keys()}

    points = mbm_attrs = mbm_point_attrs = None
    mbm_roles = mbm_meta = {}
    if "grd/mbm/points" in root:
        mbm_group = root["grd/mbm"]
        points_node = root["grd/mbm/points"]
        points = np.asarray(points_node[:])
        mbm_attrs = _native_attrs(mbm_group)
        used = mbm_group.attrs.get("used")
        if used is not None:
            mbm_attrs["used"] = _restore_plain_json(used)
        mbm_point_attrs = _native_attrs(points_node)
        by_gri = points_node.attrs.get("points_by_gri")
        if by_gri is not None:
            mbm_point_attrs["points_by_gri"] = _restore_plain_json(by_gri)
        mbm_roles = dict(mbm_group.attrs.get(ROLES_ATTR, {}))
        mbm_meta = dict(mbm_group.attrs.get(FIELD_META_ATTR, {}))

    search_points = search_attrs = search_point_attrs = None
    if "grd/search_0/points" in root:
        search_node = root["grd/search_0/points"]
        search_points = np.asarray(search_node[:])
        search_attrs = _native_attrs(root["grd/search_0"])
        search_point_attrs = _native_attrs(search_node)

    return _raw_digest(_raw_parts(
        columns,
        root_attrs=_native_attrs(root),
        mfx_attrs=_native_attrs(mfx_group),
        mfx_roles=dict(mfx_group.attrs.get(ROLES_ATTR, {})),
        mfx_meta=dict(mfx_group.attrs.get(FIELD_META_ATTR, {})),
        mbm_points=points,
        mbm_attrs=mbm_attrs,
        mbm_point_attrs=mbm_point_attrs,
        mbm_roles=mbm_roles,
        mbm_meta=mbm_meta,
        search_points=search_points,
        search_attrs=search_attrs,
        search_point_attrs=search_point_attrs,
    ))


def _write_dataset_viewer(root, ds, *, generation: str, roi_records=None,
                          image_records=None) -> None:
    """Write only the application-owned portion of one dataset store.

    The ``viewer`` group and each payload group in it carry *generation*.
    """
    viewer = root.require_group("viewer")
    viewer.attrs.update({COMPONENT_ATTR: "minflux_viewer_processing",
                         GENERATION_ATTR: generation})
    _write_payload(viewer, "dataset", _writer_info(ds), generation)
    metadata = {
        str(key): value
        for key, value in ds.metadata.items()
        if key not in _NATIVE_METADATA_KEYS | _COMPONENT_ARRAY_METADATA_KEYS
    }
    _write_payload(viewer, "metadata", metadata, generation)
    _write_payload(viewer, "state", dict(ds.state), generation)
    if roi_records:
        _write_payload(viewer, "rois", list(roi_records), generation)
    if image_records:
        _write_payload(viewer, "images", list(image_records), generation)
    _write_attr_store(viewer, "derived", ds.derived, generation)
    _write_attr_store(viewer, "derived_last", ds.derived_last, generation)


def _write_store(ds, target: Path, *, roi_records=None, generation: str | None = None) -> None:
    """Write a complete store into *target*, which is absent or a new, empty staging folder."""
    zarr, _Blosc = _zarr_modules()
    from .save import dataset_to_mfx_columns

    store = zarr.DirectoryStore(str(target))
    # Never overwrite=True: zarr then deletes and recreates the folder itself, and
    # StagingDirectory no longer recognises it when a failed save is cleaned up.
    root = zarr.group(store=store)
    _copy_native_attrs(root, ds.metadata.get("native_zarr_root_attrs"))
    root.attrs[FORMAT_ATTR] = FORMAT_ID
    root.attrs[SCHEMA_ATTR] = SCHEMA_VERSION
    root.attrs[CREATED_ATTR] = datetime.now().astimezone().isoformat(timespec="seconds")
    try:
        from .. import __version__
    except ImportError:  # pragma: no cover - defensive during isolated module use
        __version__ = "unknown"
    root.attrs[APP_VERSION_ATTR] = str(__version__)

    mfx = root.require_group("mfx")
    _copy_native_attrs(mfx, ds.metadata.get("native_zarr_mfx_attrs"))
    mfx.attrs[COMPONENT_ATTR] = "mfx"
    mfx.attrs[LAYOUT_ATTR] = "columnar-m2410"
    mfx.attrs[ROLES_ATTR] = _plain_json(getattr(ds.mfx, "roles", {}), path="mfx roles")
    mfx.attrs[FIELD_META_ATTR] = _plain_json(getattr(ds.mfx, "meta", {}), path="mfx metadata")
    columns = dataset_to_mfx_columns(ds)
    root.attrs[RAW_FINGERPRINT_ATTR] = _dataset_raw_fingerprint(ds, columns=columns)
    for key, value in columns.items():
        _write_array(mfx, str(key), value)

    points = _mbm_points(ds)
    if points is None:
        points = ds.metadata.get("mbm_points")
    search_points = ds.metadata.get("search_points")
    if points is not None or search_points is not None:
        grd = root.require_group("grd")
        if points is not None:
            mbm = grd.require_group("mbm")
            _copy_native_attrs(mbm, ds.metadata.get("native_zarr_mbm_attrs"))
            mbm.attrs[COMPONENT_ATTR] = "mbm"
            # Roles/field metadata exist only on a component; a bare points
            # array carries the same measurements without them.
            roles = getattr(getattr(ds, "mbm", None), "roles", None)
            if roles is not None:
                mbm.attrs[ROLES_ATTR] = _plain_json(roles, path="mbm roles")
            field_meta = getattr(getattr(ds, "mbm", None), "meta", None)
            if field_meta is not None:
                mbm.attrs[FIELD_META_ATTR] = _plain_json(
                    field_meta, path="mbm metadata")
            _write_array(mbm, "points", points)
            _copy_native_attrs(mbm["points"], ds.metadata.get("native_zarr_mbm_points_attrs"))
            if ds.metadata.get("mbm_points_by_gri") is not None:
                mbm["points"].attrs["points_by_gri"] = _plain_json(
                    ds.metadata["mbm_points_by_gri"], path="points_by_gri"
                )
            if ds.metadata.get("mbm_used") is not None:
                mbm.attrs["used"] = _plain_json(ds.metadata["mbm_used"], path="mbm used")
        if search_points is not None:
            search = grd.require_group("search_0")
            _copy_native_attrs(search, ds.metadata.get("native_zarr_search_attrs"))
            search.attrs[COMPONENT_ATTR] = "search_grid"
            _write_array(search, "points", search_points)
            _copy_native_attrs(
                search["points"], ds.metadata.get("native_zarr_search_points_attrs")
            )

    _write_dataset_viewer(root, ds, roi_records=roi_records,
                          generation=generation or uuid.uuid4().hex)


def _validate_store(path: Path) -> None:
    zarr, _Blosc = _zarr_modules()
    root = zarr.open(str(path), mode="r")
    if root.attrs.get(FORMAT_ATTR) != FORMAT_ID:
        raise MinfluxZarrError("Written store is missing the MINFLUX Viewer format marker.")
    if root.attrs.get(SCHEMA_ATTR) != SCHEMA_VERSION:
        raise MinfluxZarrError("Written store has an unexpected schema version.")
    if "mfx" not in root:
        raise MinfluxZarrError("Written store has no mfx component.")
    required = {"loc_x", "loc_y", "itr", "vld"}
    missing = sorted(required - set(root["mfx"].array_keys()))
    if missing:
        raise MinfluxZarrError(
            "Written mfx component is incomplete; missing " + ", ".join(missing) + "."
        )


def _image_stem(name: str) -> str:
    """Filesystem-safe image stem while preserving the Imspector label."""
    forbidden = set('<>:"/\\|?*') | {chr(code) for code in range(32)}
    reserved = {"CON", "PRN", "AUX", "NUL"} | {
        f"{prefix}{index}"
        for prefix in ("COM", "LPT")
        for index in range(1, 10)
    }
    out: list[str] = []
    for char in str(name):
        if char in forbidden:
            if not out or out[-1] != "_":
                out.append("_")
        else:
            out.append(char)
    stem = "".join(out).strip().strip(".").strip() or "image"
    return f"{stem}_" if stem.upper() in reserved else stem


def _dataset_did(ds) -> str:
    native = dict(getattr(ds, "metadata", {}).get("native_zarr_mfx_attrs") or {})
    return str(
        getattr(ds, "metadata", {}).get("msr_dataset_did")
        or native.get("did")
        or ""
    )


def _export_embedded_images(
    root_path: Path,
    datasets: list,
    dataset_ids: list[str],
    dataset_paths: list[Path],
    image_specs,
) -> list[dict]:
    """Convert selected OBF images to OME-TIFF inside the Zarr directory."""
    specs = [dict(spec) for spec in (image_specs or [])]
    if not specs:
        return []
    from .obf_image_source import ObfImageSource
    from .tiff_export import export_image_series_to_tiff

    did_to_position = {
        did: position
        for position, ds in enumerate(datasets)
        if (did := _dataset_did(ds))
    }
    used: dict[Path, set[str]] = {}
    records: list[dict] = []
    for spec in specs:
        msr_path = Path(str(spec.get("msr_path") or ""))
        raw_index = int(spec.get("raw_index", -1))
        if not msr_path.is_file() or raw_index < 0:
            raise ValueError(
                f"Embedded image source is unavailable: {msr_path} (stack {raw_index})."
            )
        source_did = str(spec.get("source_did") or "")
        position = did_to_position.get(source_did)
        if position is None:
            parent = root_path / "images" / "unassigned"
            dataset_id = None
        else:
            parent = dataset_paths[position] / "images"
            dataset_id = dataset_ids[position]
        parent.mkdir(parents=True, exist_ok=True)
        base = _image_stem(str(spec.get("name") or f"image_{raw_index}"))
        stem = base
        names = used.setdefault(parent, set())
        suffix = 1
        while stem.casefold() in {name.casefold() for name in names}:
            stem = f"{base}_{raw_index}" if suffix == 1 else f"{base}_{raw_index}_{suffix}"
            suffix += 1
        names.add(stem)
        target = parent / f"{stem}.tif"
        source = ObfImageSource(msr_path, raw_stack_index=raw_index)
        try:
            export_image_series_to_tiff(source, target)
        finally:
            source.close()
        records.append({
            "name": str(spec.get("name") or stem),
            "source_did": source_did,
            "raw_stack_index": raw_index,
            "dataset_id": dataset_id,
            "path": target.relative_to(root_path).as_posix(),
            "format": "ome-tiff",
        })
    return records


def _write_image_manifest(store_path: Path, records: list[dict],
                          generation: str | None = None) -> None:
    if not records:
        return
    zarr, _Blosc = _zarr_modules()
    root = zarr.open_group(str(store_path), mode="a")
    viewer = root.require_group("viewer")
    _write_payload(viewer, "images", records, generation)


def _stored_image_records(path: Path) -> list[dict]:
    zarr, _Blosc = _zarr_modules()
    root = zarr.open_group(str(path), mode="r")
    if "viewer" not in root:
        return []
    records = _read_payload(root["viewer"], "images", [])
    return [dict(record) for record in records] if isinstance(records, list) else []


def _ensure_requested_images_are_present(
    existing_records: list[dict], image_specs
) -> None:
    requested = {
        (str(spec.get("source_did") or ""), int(spec.get("raw_index", -1)))
        for spec in (image_specs or [])
    }
    if not requested:
        return
    existing = {
        (str(record.get("source_did") or ""), int(record.get("raw_stack_index", -1)))
        for record in existing_records
    }
    missing = requested - existing
    if missing:
        raise MinfluxZarrError(
            "Processing-only update cannot add or replace embedded images. "
            "Choose 'Replace complete store' for this save."
        )


def _stored_raw_fingerprint(path: Path) -> str:
    zarr, _Blosc = _zarr_modules()
    root = zarr.open_group(str(path), mode="r")
    declared = str(root.attrs.get(RAW_FINGERPRINT_ATTR) or "")
    # Always hash the actual store: the recorded digest is an integrity check,
    # not an authority that could conceal an externally changed raw chunk.
    # Loading also lets pre-fingerprint stores use the same safe update path.
    actual = _store_raw_fingerprint(root)
    if declared and declared != actual:
        raise MinfluxZarrError(
            f"Stored raw data in '{path.name}' no longer matches its recorded "
            "fingerprint. Processing-only update was refused."
        )
    return actual


@dataclasses.dataclass
class _ViewerSwap:
    """One ``viewer`` group of a processing-only update, from install to undo.

    ``recorded`` is the old group as the update recorded it before reading it
    (None if there was none). Each later step keeps its own record:
    ``backup_pin`` once the old group has moved aside, ``installed`` once the
    staged group holds the name. Every step checks a group against its record
    before touching it.
    """

    staged: Path
    target: Path
    recorded: DirectoryPin | None
    backup: Path | None = None
    backup_pin: DirectoryPin | None = None
    installed: DirectoryPin | None = None


def _replace_viewer_directories(root: Path, swaps: list[_ViewerSwap]) -> None:
    """Install staged viewer groups as one transaction that deletes no data.

    Each old group moves to a private backup name, only while it still holds
    exactly what the update recorded, and its staged successor is installed
    with a non-replacing move. If any step fails, every begun swap is undone in
    reverse order, continuing past failures: an installation is removed only
    while it holds exactly what this update put there, and a backup returns
    only while it is unchanged and its name is vacant. Whatever cannot be
    undone stays where it is and is reported, with every location, in a
    MinfluxZarrError raised from the original failure; a note left in *root*
    keeps the store from opening until that is resolved. Once every group is
    installed, the backups are removed (see retire_directory).
    """
    staged: list[DirectoryPin] = []
    for swap in swaps:
        pin = pin_directory(swap.staged)
        if pin is None:
            raise MinfluxZarrError(f"The prepared processing state {swap.staged} is missing.")
        staged.append(pin)
    begun: list[_ViewerSwap] = []
    try:
        for swap, staged_pin in zip(swaps, staged):
            begun.append(swap)
            if swap.recorded is not None:
                backup = swap.target.with_name(f"{_VIEWER_BACKUP_PREFIX}{uuid.uuid4().hex}")
                swap.backup_pin = move_aside(swap.target, backup, swap.recorded)
                swap.backup = backup
            swap.installed = install_directory(swap.staged, swap.target, staged_pin)
    except Exception as exc:
        unresolved = _undo_viewer_swaps(begun)
        if getattr(exc, "left_at", None) is not None:
            unresolved.insert(0, str(exc))
        if unresolved:
            message = (
                "The processing-only update failed and could not be completely "
                "undone. " + " ".join(unresolved) + " Raw data are unchanged and "
                "nothing another program created was removed.")
            raise MinfluxZarrError(message + _record_unresolved(root, message)) from exc
        raise
    for swap in swaps:
        if swap.backup is not None and swap.backup_pin is not None:
            retire_directory(swap.backup, swap.backup_pin, swap.backup.with_name(
                f"{_VIEWER_DISCARD_PREFIX}{uuid.uuid4().hex}"))


def _undo_viewer_swaps(begun: list[_ViewerSwap]) -> list[str]:
    """Undo begun swaps in reverse; return what could not be undone."""
    unresolved: list[str] = []
    for swap in reversed(begun):
        kept = (f" This update had moved its previous processing state to {swap.backup}."
                if swap.backup is not None else "")
        if swap.installed is not None:
            discard = swap.target.with_name(f"{_VIEWER_DISCARD_PREFIX}{uuid.uuid4().hex}")
            try:
                moved = move_aside(swap.target, discard, swap.installed)
            except OSError as exc:
                unresolved.append(
                    f"{swap.target} still holds this update's processing state or "
                    f"another program's data and was left in place: {exc}{kept}")
                continue
            discard_directory(discard, moved)
        if swap.backup is None or swap.backup_pin is None:
            continue
        try:
            install_directory(swap.backup, swap.target, swap.backup_pin)
        except OSError as exc:
            unresolved.append(f"{swap.target} could not be restored: {exc}{kept}")
    return unresolved


def _refuse_save_over_unresolved(store: Path) -> None:
    """Replace nothing in a store that an earlier update could not complete or
    undo (see _record_unresolved), or whose enclosing project holds such a
    note: what that update kept there may be another program's data."""
    places = [store]
    project = _enclosing_project(store)
    if project is not None:
        places.append(project)
    notes = [note for place in places for note in sorted(place.glob(f"{_UNRESOLVED_PREFIX}*"))]
    if notes:
        raise MinfluxZarrError(
            f"An earlier save of '{store.name}' could not be completed or undone and "
            f"left the note {notes[0]}. What it kept may not be its own, so nothing was "
            "changed: recover its processing state and remove the note first, or save "
            "to another name.")


def _record_unresolved(root: Path, message: str) -> str:
    """Leave *message* in the store *root*, which then does not open until it
    is removed; return the sentence that tells the caller so."""
    note = root / f"{_UNRESOLVED_PREFIX}{uuid.uuid4().hex}.txt"
    try:
        with open(note, "x", encoding="utf-8") as handle:
            handle.write(message + "\n")
    except OSError as exc:
        return f" This could not be noted in the store ({exc})."
    return (" The store does not open until its processing state is recovered and "
            f"the note {note} is removed.")


def _enclosing_project(path: Path) -> Path | None:
    """The project directory that *path* is a dataset of, if any."""
    if path.parent.name != "datasets":
        return None
    project = path.parent.parent
    try:
        attrs = json.loads((project / ".zattrs").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if isinstance(attrs, dict) and attrs.get(FORMAT_ATTR) == PROJECT_FORMAT_ID:
        return project
    return None


def _preserve_unknown_viewer_content(
    existing: Path,
    staged: Path,
    *,
    known_children: set[str],
) -> None:
    """Carry forward viewer extensions this application version does not own."""
    if not existing.is_dir():
        return
    for child in existing.iterdir():
        if child.name.startswith(".") or child.name in known_children:
            continue
        destination = staged / child.name
        if child.is_dir():
            shutil.copytree(child, destination)
        else:
            shutil.copy2(child, destination)
    zarr, _Blosc = _zarr_modules()
    old_group = zarr.open_group(str(existing), mode="r")
    new_group = zarr.open_group(str(staged), mode="a")
    for key, value in old_group.attrs.asdict().items():
        if str(key) not in new_group.attrs:
            new_group.attrs[str(key)] = value


def update_minflux_zarr_viewer(
    ds,
    path: str | Path,
    *,
    roi_records=None,
    image_specs=None,
) -> Path:
    """Replace only ``viewer/`` after proving the canonical raw data matches.

    A dataset of a project is refused: updated alone, it would no longer
    belong to the same save as the rest of the project. Save the project with
    update_minflux_zarr_project_viewer instead.
    """
    target = Path(path).resolve()
    recorded = pin_directory(target / "viewer")      # before anything reads it
    project = _enclosing_project(target)
    if project is not None:
        raise MinfluxZarrError(
            f"'{target.name}' is a dataset of the project '{project.name}'. Updating "
            "its processing state alone would leave the project's datasets from "
            "different saves, so nothing was changed; save the whole project "
            "instead (update_minflux_zarr_project_viewer).")
    _refuse_save_over_unresolved(target)
    zarr, _Blosc = _zarr_modules()
    root = zarr.open_group(str(target), mode="r")
    if root.attrs.get(FORMAT_ATTR) != FORMAT_ID:
        raise MinfluxZarrError(
            "Processing-only update requires an existing single-dataset "
            "MINFLUX Viewer Zarr store."
        )
    if _stored_raw_fingerprint(target) != _dataset_raw_fingerprint(ds):
        raise MinfluxZarrError(
            "Canonical raw data differs from the existing Zarr store. "
            "Processing-only update was refused; choose 'Replace complete store' "
            "only if replacing its raw data is intentional."
        )
    image_records = _stored_image_records(target)
    _ensure_requested_images_are_present(image_records, image_specs)

    staging = StagingDirectory(target.parent, f".{target.name}.viewer-tmp-")
    with staging as temp:
        staged_root = temp / "dataset"
        staged = zarr.group(store=zarr.DirectoryStore(str(staged_root)), overwrite=True)
        _write_dataset_viewer(
            staged,
            ds,
            roi_records=roi_records,
            image_records=image_records,
            generation=uuid.uuid4().hex,
        )
        _preserve_unknown_viewer_content(
            target / "viewer",
            staged_root / "viewer",
            known_children={
                "dataset", "metadata", "state", "rois", "images",
                "derived", "derived_last",
            },
        )
        staging.seal()
        _replace_viewer_directories(
            target, [_ViewerSwap(staged_root / "viewer", target / "viewer", recorded)])
    return target


ZIP_SUFFIX = ".zarr.zip"


def _resolve_output_path(path: Path, *, overwrite: bool) -> Path:
    """Keep a no-overwrite output's final name, including late links/junctions."""
    if overwrite:
        return path.resolve()
    if os.path.lexists(path):
        raise FileExistsError(f"Refusing to overwrite existing output: {path}")
    return path.parent.resolve() / path.name


def is_zipped_store(path) -> bool:
    """True for a sealed ``.zarr.zip`` package."""
    return str(path).lower().endswith(ZIP_SUFFIX)


def pack_minflux_zarr(store_path, zip_path=None) -> Path:
    """Seal a directory store into one ``.zarr.zip`` file.

    The zip is a **sealed archive**, deliberately not the working format. A
    processing-only update replaces members of ``viewer/``, and a zip cannot
    replace a member: writing one again appends a second copy of the same name.
    Readers then disagree — ``zipfile`` and Zarr take the last entry, while some
    archive tools take the first — and the file grows on every save. So the
    directory store stays editable and this produces a distribution copy.

    Members are stored uncompressed: the chunks are already Blosc-compressed, so
    deflating them again costs time and saves nothing. ZIP64 is enabled, which
    lifts the 4 GiB and 65,535-member ceilings.
    """
    import zipfile

    source = Path(store_path).resolve()
    if not source.is_dir():
        raise MinfluxZarrError(f"Not a Zarr directory store: '{source.name}'.")
    target = Path(zip_path) if zip_path else source.with_name(
        source.name[:-5] + ZIP_SUFFIX if source.name.lower().endswith(".zarr")
        else source.name + ZIP_SUFFIX)
    target.parent.mkdir(parents=True, exist_ok=True)

    temp = target.with_name(f".{target.name}.tmp-{uuid.uuid4().hex}")
    try:
        with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_STORED,
                             allowZip64=True) as archive:
            for item in sorted(source.rglob("*")):
                if item.is_file():
                    archive.write(item, item.relative_to(source).as_posix())
        replace_file(temp, target)
    finally:
        if temp.exists():
            temp.unlink()
    return target


def unpack_minflux_zarr(zip_path, out_dir=None) -> Path:
    """Extract a sealed ``.zarr.zip`` back to an editable directory store."""
    import zipfile

    source = Path(zip_path).resolve()
    if not source.is_file():
        raise MinfluxZarrError(f"Not a zipped Zarr package: '{source.name}'.")
    name = source.name[:-len(ZIP_SUFFIX)] + ".zarr" if is_zipped_store(source)         else source.stem
    target = Path(out_dir) / name if out_dir else source.with_name(name)
    target = _resolve_output_path(target, overwrite=False)
    target.parent.mkdir(parents=True, exist_ok=True)

    staging = StagingDirectory(target.parent, f".{target.name}.tmp-")
    with staging as temp:
        with zipfile.ZipFile(source) as archive:
            seen: set[str] = set()
            for info in archive.infolist():
                if info.filename in seen:
                    raise MinfluxZarrError(
                        f"'{source.name}' contains duplicate member "
                        f"'{info.filename}'; it was written by appending rather "
                        "than repacking and its contents are ambiguous.")
                seen.add(info.filename)
            archive.extractall(temp)
        install_directory(temp, target, staging.seal())
    return target


def write_minflux_zarr_package(
    datasets,
    path,
    *,
    overwrite: bool = True,
    roi_records=None,
    image_specs=None,
    name: str | None = None,
) -> Path:
    """Write one sealed ``.zarr.zip``: the same store, in a single file.

    The store is built in a temporary directory and packed, rather than written
    into a zip directly: the writer validates the finished tree before it is
    installed, and a zip cannot be revalidated in place. The temporary directory
    sits beside the target so the final rename stays on one filesystem.

    Accepts one dataset or a list; a list of more than one writes the project
    layout, matching :func:`write_minflux_zarr_project`.
    """
    members = list(datasets) if isinstance(datasets, (list, tuple)) else [datasets]
    if not members:
        raise MinfluxZarrError("Nothing to save: no dataset supplied.")

    target = Path(path)
    if not target.name.lower().endswith(ZIP_SUFFIX):
        target = target.with_name(target.name + ZIP_SUFFIX)
    target = _resolve_output_path(target, overwrite=overwrite)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing package: {target}")
    if target.exists() and not target.is_file():
        raise MinfluxZarrError(
            f"Package path exists and is not a file: {target}")

    # Until the package is packed, a failure removes the staging folder as a
    # whole, while it is still the folder made here; from then on, only what
    # was prepared in it is removed (see StagingDirectory).
    prepared = StagingDirectory(target.parent, f".{target.name}.tmp-")
    with prepared as staging:
        store = staging / (target.name[: -len(ZIP_SUFFIX)] + ".zarr")
        if len(members) > 1:
            write_minflux_zarr_project(
                members, store, overwrite=True, roi_records=roi_records,
                image_specs=image_specs, name=name,
            )
        else:
            write_minflux_zarr(
                members[0], store, overwrite=True, roi_records=roi_records,
                image_specs=image_specs,
            )
        packed = pack_minflux_zarr(store, staging / target.name)
        prepared.seal()
        if overwrite:
            replace_file(packed, target)
        else:
            publish_new(packed, target)
    return target


def _restore_store(backup: Path, backup_pin: DirectoryPin, target: Path) -> None:
    """Return the original store, only while it is unchanged and *target* vacant."""
    try:
        install_directory(backup, target, backup_pin)
    except OSError as exc:
        raise MinfluxZarrError(
            f"{target} could not be restored: {exc} This save had moved the original "
            f"store to {backup}; check that it is still complete there before using it."
        ) from exc


def _move_store_aside(target: Path,
                      recorded: DirectoryPin | None) -> tuple[Path, DirectoryPin] | None:
    """Move the store this save replaces to a private backup name.

    Only the store *recorded* before the save began moves, and only while it
    still holds exactly what was recorded. None if there was none, or it is
    gone: the new store is then installed without replacing anything, and
    anything another program put at *target* is refused.
    """
    if recorded is None or not os.path.lexists(target):
        return None
    backup = target.with_name(f".{target.name}.backup-{uuid.uuid4().hex}")
    return backup, move_aside(target, backup, recorded)


def _retire_store(backup: Path, backup_pin: DirectoryPin, target: Path) -> None:
    """Remove the replaced store once the new one is installed (see retire_directory)."""
    retire_directory(backup, backup_pin,
                     target.with_name(f".{target.name}.discard-{uuid.uuid4().hex}"))


def write_minflux_zarr(
    ds,
    path: str | Path,
    *,
    overwrite: bool = True,
    viewer_only: bool = False,
    roi_records=None,
    image_specs=None,
) -> Path:
    """Transactionally write one self-contained MINFLUX Viewer Zarr v2 store."""
    target = Path(path)
    if target.suffix.lower() != ".zarr":
        target = target.with_suffix(".zarr")
    target = _resolve_output_path(target, overwrite=overwrite)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing Zarr store: {target}")
    if target.exists() and not target.is_dir():
        raise ValueError(f"Zarr output path exists and is not a directory: {target}")
    if overwrite and target.exists() and viewer_only:
        return update_minflux_zarr_viewer(
            ds, target, roi_records=roi_records, image_specs=image_specs,
        )
    # The store this save replaces; anything else at the name later is refused.
    recorded = pin_directory(target) if overwrite else None
    if recorded is not None:
        _refuse_save_over_unresolved(target)
    generation = uuid.uuid4().hex

    staging = StagingDirectory(target.parent, f".{target.name}.tmp-")
    with staging as temp:
        _write_store(ds, temp, roi_records=roi_records, generation=generation)
        image_records = _export_embedded_images(
            temp, [ds], ["d000000"], [temp], image_specs,
        )
        _write_image_manifest(temp, image_records, generation)
        _validate_store(temp)
        pin = staging.seal()
        aside = _move_store_aside(target, recorded)
        try:
            install_directory(temp, target, pin)
        except Exception:
            if aside is not None:
                _restore_store(*aside, target)
            raise
        if aside is not None:
            _retire_store(*aside, target)
    return target


def _project_manifest(datasets: list, dataset_ids: list[str], *, name: str | None) -> dict:
    group_ids = {
        str(ds.state.get("overlay_id") or ds.state.get("render_group_id") or "")
        for ds in datasets
    }
    is_overlay = len(datasets) > 1 and len(group_ids - {""}) == 1
    return {
        "name": str(name or "MINFLUX acquisition"),
        "is_overlay": is_overlay,
        "datasets": [
            {
                "id": dataset_id,
                "name": str(getattr(ds, "name", dataset_id)),
                "order": int(ds.state.get("overlay_order", position + 1)),
                "did": _dataset_did(ds),
            }
            for position, (dataset_id, ds) in enumerate(zip(dataset_ids, datasets))
        ],
    }


def _write_project_viewer(
    root,
    datasets: list,
    dataset_ids: list[str],
    *,
    name: str | None,
    generation: str,
    roi_records=None,
    image_records=None,
) -> None:
    """Write only the application-owned portion of a project store."""
    viewer = root.require_group("viewer")
    viewer.attrs.update({COMPONENT_ATTR: "minflux_viewer_project",
                         GENERATION_ATTR: generation})
    _write_payload(viewer, "project", _project_manifest(datasets, dataset_ids, name=name),
                   generation)
    if roi_records:
        _write_payload(viewer, "rois", list(roi_records), generation)
    if image_records:
        _write_payload(viewer, "images", list(image_records), generation)


def update_minflux_zarr_project_viewer(
    datasets,
    path: str | Path,
    *,
    roi_records=None,
    image_specs=None,
    name: str | None = None,
) -> Path:
    """Replace project/child viewer groups after matching every raw member."""
    members = list(datasets)
    target = Path(path).resolve()
    root_recorded = pin_directory(target / "viewer")   # before anything reads it
    _refuse_save_over_unresolved(target)
    zarr, _Blosc = _zarr_modules()
    root = zarr.open_group(str(target), mode="r")
    if root.attrs.get(FORMAT_ATTR) != PROJECT_FORMAT_ID or "viewer" not in root:
        raise MinfluxZarrError(
            "Processing-only update requires an existing multi-dataset "
            "MINFLUX Viewer Zarr project."
        )
    manifest = _read_payload(root["viewer"], "project", {})
    specs = list(manifest.get("datasets") or []) if isinstance(manifest, dict) else []
    # Each member's group as it is before anything below reads it.
    member_recorded = {
        str(spec.get("id") or ""): pin_directory(
            target / "datasets" / str(spec.get("id") or "") / "viewer")
        for spec in specs
    }
    if len(specs) != len(members):
        raise MinfluxZarrError(
            f"Existing project has {len(specs)} dataset(s), but this save has "
            f"{len(members)}. Processing-only update was refused."
        )

    available = []
    for spec in specs:
        dataset_id = str(spec.get("id") or "")
        child = target / "datasets" / dataset_id
        available.append({
            "id": dataset_id,
            "did": str(spec.get("did") or ""),
            "fingerprint": _stored_raw_fingerprint(child),
        })

    mapped_ids: list[str] = []
    unmatched = list(available)
    for member in members:
        fingerprint = _dataset_raw_fingerprint(member)
        did = _dataset_did(member)
        candidates = [item for item in unmatched if item["fingerprint"] == fingerprint]
        if did:
            did_candidates = [item for item in candidates if item["did"] == did]
            if did_candidates:
                candidates = did_candidates
        if len(candidates) != 1:
            detail = "does not match" if not candidates else "matches ambiguously"
            raise MinfluxZarrError(
                f"Canonical raw data for '{getattr(member, 'name', 'dataset')}' "
                f"{detail} the existing project. Processing-only update was refused."
            )
        chosen = candidates[0]
        unmatched.remove(chosen)
        mapped_ids.append(chosen["id"])

    image_records = _stored_image_records(target)
    _ensure_requested_images_are_present(image_records, image_specs)
    id_remap = {
        f"d{position:06d}": dataset_id
        for position, dataset_id in enumerate(mapped_ids)
    }
    remapped_rois = []
    for record in roi_records or []:
        payload = dict(record)
        saved_id = str(payload.get("dataset_id") or "")
        if saved_id in id_remap:
            payload["dataset_id"] = id_remap[saved_id]
        remapped_rois.append(payload)
    # One generation for every group this update writes: a reopened project
    # whose groups disagree holds parts of different saves.
    generation = uuid.uuid4().hex

    staging = StagingDirectory(target.parent, f".{target.name}.viewer-tmp-")
    with staging as temp:
        staged_project = temp / "project"
        staged_root = zarr.group(
            store=zarr.DirectoryStore(str(staged_project)), overwrite=True
        )
        _write_project_viewer(
            staged_root,
            members,
            mapped_ids,
            name=name,
            generation=generation,
            roi_records=remapped_rois,
            image_records=image_records,
        )
        _preserve_unknown_viewer_content(
            target / "viewer",
            staged_project / "viewer",
            known_children={"project", "rois", "images"},
        )
        swaps: list[_ViewerSwap] = []
        for member, dataset_id in zip(members, mapped_ids):
            staged_child = temp / "children" / dataset_id
            child_root = zarr.group(
                store=zarr.DirectoryStore(str(staged_child)), overwrite=True
            )
            _write_dataset_viewer(child_root, member, generation=generation)
            _preserve_unknown_viewer_content(
                target / "datasets" / dataset_id / "viewer",
                staged_child / "viewer",
                known_children={
                    "dataset", "metadata", "state", "rois", "images",
                    "derived", "derived_last",
                },
            )
            swaps.append(_ViewerSwap(
                staged_child / "viewer", target / "datasets" / dataset_id / "viewer",
                member_recorded[dataset_id]))
        swaps.append(_ViewerSwap(staged_project / "viewer", target / "viewer", root_recorded))
        staging.seal()
        _replace_viewer_directories(target, swaps)
    return target


def _validate_project(path: Path) -> None:
    zarr, _Blosc = _zarr_modules()
    root = zarr.open_group(str(path), mode="r")
    if root.attrs.get(FORMAT_ATTR) != PROJECT_FORMAT_ID:
        raise MinfluxZarrError("Written store is missing the project format marker.")
    manifest = _read_payload(root["viewer"], "project", {})
    members = list(manifest.get("datasets") or []) if isinstance(manifest, dict) else []
    if not members:
        raise MinfluxZarrError("Written project contains no datasets.")
    for member in members:
        _validate_store(path / "datasets" / str(member["id"]))


def write_minflux_zarr_project(
    datasets,
    path: str | Path,
    *,
    overwrite: bool = True,
    viewer_only: bool = False,
    roi_records=None,
    image_specs=None,
    name: str | None = None,
) -> Path:
    """Transactionally write a multi-dataset acquisition/overlay bundle."""
    target = Path(path)
    if target.suffix.lower() != ".zarr":
        target = target.with_suffix(".zarr")
    target = _resolve_output_path(target, overwrite=overwrite)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing Zarr project: {target}")
    if target.exists() and not target.is_dir():
        raise ValueError(f"Zarr output path exists and is not a directory: {target}")
    if overwrite and target.exists() and viewer_only:
        return update_minflux_zarr_project_viewer(
            datasets,
            target,
            roi_records=roi_records,
            image_specs=image_specs,
            name=name,
        )
    # The store this save replaces; anything else at the name later is refused.
    recorded = pin_directory(target) if overwrite else None
    if recorded is not None:
        _refuse_save_over_unresolved(target)
    generation = uuid.uuid4().hex          # shared by the root and every member

    staging = StagingDirectory(target.parent, f".{target.name}.tmp-")
    with staging as temp:
        zarr, _Blosc = _zarr_modules()
        root = zarr.group(store=zarr.DirectoryStore(str(temp)))      # not overwrite=True, see _write_store
        root.attrs[FORMAT_ATTR] = PROJECT_FORMAT_ID
        root.attrs[SCHEMA_ATTR] = PROJECT_SCHEMA_VERSION
        root.attrs[CREATED_ATTR] = datetime.now().astimezone().isoformat(timespec="seconds")
        try:
            from .. import __version__
        except ImportError:  # pragma: no cover
            __version__ = "unknown"
        root.attrs[APP_VERSION_ATTR] = str(__version__)
        root.require_group("datasets")
        # Accept a lazy acquisition iterator. Only the small project identity
        # records survive each write, never all members' localization arrays.
        from types import SimpleNamespace

        members, dataset_ids, dataset_paths = [], [], []
        iterator = iter(datasets)
        position = 0
        while True:
            try:
                ds = next(iterator)
            except StopIteration:
                break
            dataset_id = f"d{position:06d}"
            child = temp / "datasets" / dataset_id
            _write_store(ds, child, generation=generation)
            members.append(SimpleNamespace(
                name=ds.name, state=dict(ds.state),
                metadata={"msr_dataset_did": _dataset_did(ds)}))
            dataset_ids.append(dataset_id)
            dataset_paths.append(child)
            position += 1
            del ds
        if not members:
            raise ValueError("A MINFLUX Viewer Zarr project requires at least one dataset.")
        image_records = _export_embedded_images(
            temp, members, dataset_ids, dataset_paths, image_specs,
        )
        _write_project_viewer(
            root,
            members,
            dataset_ids,
            name=name,
            generation=generation,
            roi_records=roi_records,
            image_records=image_records,
        )
        _validate_project(temp)
        pin = staging.seal()
        aside = _move_store_aside(target, recorded)
        try:
            install_directory(temp, target, pin)
        except Exception:
            if aside is not None:
                _restore_store(*aside, target)
            raise
        if aside is not None:
            _retire_store(*aside, target)
    return target


def _require_schema(root) -> str:
    if root.attrs.get(FORMAT_ATTR) != FORMAT_ID:
        raise MinfluxZarrError(
            "This is not a MINFLUX Viewer Zarr dataset (format marker missing). "
            "Legacy flat-column and raw Imspector stores are not opened by this path."
        )
    version = str(root.attrs.get(SCHEMA_ATTR, ""))
    try:
        major = int(version.split(".", 1)[0])
    except (TypeError, ValueError):
        raise MinfluxZarrError(f"Invalid MINFLUX Viewer schema version: {version!r}") from None
    if major != 1:
        raise MinfluxZarrError(
            f"Unsupported MINFLUX Viewer Zarr schema {version!r}; this build supports 1.x."
        )
    return version


def load_minflux_zarr(path: str | Path, prefs: dict | None = None):
    """Load a marked MINFLUX Viewer Zarr v2 store into the canonical model."""
    source = Path(path).resolve()
    if not source.exists():
        raise FileNotFoundError(f"File not found: {source}")
    return _read_consistently(source, lambda root: _dataset_from_node(root, source, prefs))


def _dataset_from_node(root, source: Path, prefs: dict | None = None,
                       check: _ReadCheck | None = None):
    """Build one dataset from an already-open store node.

    Taking the **node** rather than a path is what lets a project's child
    datasets load out of a sealed ``.zarr.zip``: inside a package there is no
    ``<pkg>/datasets/d000000`` directory to open, only a group in the archive.
    Every processing group read must belong to the save *check* holds (a
    project's), or to one save of its own; see _read_consistently.
    """
    if check is None:
        check = _ReadCheck()
    zarr, _Blosc = _zarr_modules()
    from minflux_viewer.core.loader_format_readers import load_from_mfx_columns

    from .dataset import AttributeComponent

    schema = _require_schema(root)
    if "mfx" not in root:
        raise MinfluxZarrError("MINFLUX Viewer Zarr dataset has no mfx component.")
    mfx_group = root["mfx"]
    columns = {str(key): np.asarray(mfx_group[key][:]) for key in mfx_group.array_keys()}
    required = {"loc_x", "loc_y", "itr", "vld"}
    missing = sorted(required - set(columns))
    if missing:
        raise MinfluxZarrError("Incomplete mfx component; missing " + ", ".join(missing) + ".")

    # The canonical builder also exposes the scalar DCR alias that a vector
    # source has. No record-table reconstruction is needed to restore it.
    if "dcr_0" in columns and "dcr" not in columns:
        columns["dcr"] = columns["dcr_0"]

    ds = load_from_mfx_columns(
        columns,
        name=source.name,
        folder=str(source.parent),
        datetime_str=datetime.fromtimestamp(source.stat().st_mtime).strftime(
            "%Y-%b-%d, %H:%M:%S"
        ),
        recent_path=str(source),
        prefs=prefs,
    )
    ds.metadata["native_zarr_root_attrs"] = _native_attrs(root)
    ds.metadata["native_zarr_mfx_attrs"] = _native_attrs(mfx_group)
    ds.mfx.roles = dict(mfx_group.attrs.get(ROLES_ATTR, ds.mfx.roles))
    ds.mfx.meta = dict(mfx_group.attrs.get(FIELD_META_ATTR, ds.mfx.meta))

    if "grd/mbm/points" in root:
        mbm_group = root["grd/mbm"]
        points_node = root["grd/mbm/points"]
        points = np.asarray(points_node[:])
        ds.mbm = AttributeComponent(
            {"points": points},
            roles=dict(mbm_group.attrs.get(ROLES_ATTR, {})),
            meta=dict(mbm_group.attrs.get(FIELD_META_ATTR, {})),
        )
        ds.metadata["mbm_points"] = points
        ds.metadata["native_zarr_mbm_attrs"] = _native_attrs(mbm_group)
        ds.metadata["native_zarr_mbm_points_attrs"] = _native_attrs(points_node)
        points_by_gri = points_node.attrs.get("points_by_gri")
        if points_by_gri is not None:
            ds.metadata["mbm_points_by_gri"] = _restore_plain_json(points_by_gri)
        used = mbm_group.attrs.get("used")
        if used is not None:
            ds.metadata["mbm_used"] = _restore_plain_json(used)
    if "grd/search_0/points" in root:
        search_group = root["grd/search_0"]
        points_node = root["grd/search_0/points"]
        ds.metadata["search_points"] = np.asarray(points_node[:])
        ds.metadata["native_zarr_search_attrs"] = _native_attrs(search_group)
        ds.metadata["native_zarr_search_points_attrs"] = _native_attrs(points_node)

    where = f"{root.path}/viewer" if root.path else "viewer"
    if "viewer" not in root:
        if _recovery_copies(root):
            raise _ReadRaced(f"{where} is missing, but copies of it were kept")
        check.see(None, where)
    else:
        viewer = root["viewer"]
        check.see(_fresh_attrs(viewer).get(GENERATION_ATTR), where)
        saved_metadata = _read_payload(viewer, "metadata", {}, check)
        if not isinstance(saved_metadata, dict):
            raise MinfluxZarrError("Viewer metadata payload must be a dictionary.")
        ds.metadata.update(saved_metadata)
        state = _read_payload(viewer, "state", {}, check)
        if not isinstance(state, dict):
            raise MinfluxZarrError("Viewer state payload must be a dictionary.")
        ds.state.update(state)
        info = _read_payload(viewer, "dataset", {}, check)
        if isinstance(info, dict):
            cal = dict(info.get("calibration") or {})
            if cal.get("z_scaling_factor") is not None:
                ds.cali.z_scaling_factor = float(cal["z_scaling_factor"])
            if cal.get("pixel_size_nm") is not None:
                ds.cali.pixel_size = float(cal["pixel_size_nm"])
            if cal.get("loc_precision_nm") is not None:
                ds.cali.loc_precision = np.asarray(cal["loc_precision_nm"], dtype=float)
            channel = dict(info.get("channel") or {})
            for key in ("num_channels", "cut1", "cut2", "do_trace", "keep_ch3"):
                if key in channel:
                    setattr(ds.channel, key, channel[key])
        for key, value in _read_attr_store(viewer, "derived", check).items():
            ds.derived[key] = value
            if np.asarray(value).ndim == 1 and np.asarray(value).size == ds.prop.num_loc:
                ds.attr[key] = value
                if key not in ds.prop.attr_names:
                    ds.prop.attr_names.append(key)
        for key, value in _read_attr_store(viewer, "derived_last", check).items():
            ds.derived_last[key] = value
        roi_records = _read_payload(viewer, "rois", [], check)
        if isinstance(roi_records, list) and roi_records:
            ds.metadata["minflux_viewer_roi_records"] = roi_records
        image_records = _read_payload(viewer, "images", [], check)
        check.see(_fresh_attrs(viewer).get(GENERATION_ATTR), where)
        if isinstance(image_records, list) and image_records:
            resolved_images = []
            for record in image_records:
                item = dict(record)
                item["absolute_path"] = str(source / str(item.get("path") or ""))
                if is_zipped_store(source):
                    item["package_path"] = str(source)
                resolved_images.append(item)
            ds.metadata["minflux_viewer_images"] = resolved_images

    mask = ds.state.get("filter_mask")
    if mask is not None:
        mask = np.asarray(mask, dtype=bool).ravel()
        if mask.size != ds.prop.num_loc:
            raise MinfluxZarrError(
                f"Saved filter mask has {mask.size} rows; expected {ds.prop.num_loc}."
            )
        ds.filter_mask = mask
    ds.metadata["source_format"] = "minflux-viewer zarr v2"
    _restore_acquisition_facts(ds)
    ds.metadata["minflux_viewer_schema_version"] = schema
    ds.metadata["minflux_viewer_zarr_path"] = str(source)
    return ds


def materialize_image(record: dict) -> Path | None:
    """An on-disk path for an embedded image record, or ``None``.

    A directory store already has the file. A sealed package does not: its
    ``absolute_path`` points *inside* the zip, so the member is extracted once
    to a temp file and that path returned. Without this, images restored from a
    ``.zarr.zip`` silently fell back to reopening the original ``.msr`` -- which
    only worked while that file was still on disk at its original location.
    """
    import zipfile

    direct = Path(str(record.get("absolute_path") or ""))
    if direct.is_file():
        return direct
    package = str(record.get("package_path") or "")
    member = str(record.get("path") or "")
    if not package or not member or not Path(package).is_file():
        return None

    from .image_materialization import IMAGE_CACHE
    try:
        return IMAGE_CACHE.materialize(record)
    except (KeyError, ValueError, OSError, zipfile.BadZipFile):
        return None


def _recovery_copies(node) -> list[str]:
    """Store-relative paths of ``viewer`` backups an interrupted update kept.

    Groups being removed (``.viewer.discard-*``) are never among them.
    """
    prefix = f"{node.path}/" if node.path else ""
    return [prefix + str(name) for name in sorted(node.store.listdir(node.path))
            if str(name).startswith(_VIEWER_BACKUP_PREFIX)]


def _save_label(generation: Any) -> str:
    return f"save {str(generation)[:12]}" if generation else "a save with no recorded id"


def _copy_attrs(store, path: str) -> dict | None:
    """The attributes of a group in a kept copy, None if none can be read;
    another program may have put anything there."""
    try:
        attrs = json.loads(store[f"{path}/.zattrs"])
    except (KeyError, OSError, ValueError):
        return None
    return attrs if isinstance(attrs, dict) else None


def _copy_status(store, path: str) -> str:
    """Whether the kept ``viewer`` copy at store key *path* looks complete,
    and which save it holds. A listing cannot show more."""
    attrs = _copy_attrs(store, path)
    if attrs is None:
        return "incomplete: it has no readable group attributes"
    generation = attrs.get(GENERATION_ATTR)
    parts = (("project",) if attrs.get(COMPONENT_ATTR) == "minflux_viewer_project"
             else ("dataset", "metadata", "state", "derived", "derived_last"))
    missing = []
    for part in parts:
        part_attrs = _copy_attrs(store, f"{path}/{part}")
        if part_attrs is None:
            missing.append(part)
            continue
        if part_attrs.get(GENERATION_ATTR) not in (None, generation):
            return f"incomplete: its {part} group is from another save"
    if missing:
        return "incomplete: it has no " + ", ".join(missing)
    return f"looks complete, {_save_label(generation)}"


def _copies_report(root) -> str:
    """The kept ``viewer`` copies and the current groups' saves, without
    promising that any copy restores the store."""
    nodes = [root]
    if "datasets" in root:
        members = root["datasets"]
        nodes += [members[name] for name in sorted(members.group_keys())]
    copies, current = [], []
    for node in nodes:
        prefix = f"{node.path}/" if node.path else ""
        if "viewer" in node:
            generation = _fresh_attrs(node["viewer"]).get(GENERATION_ATTR)
            current.append(f"{prefix}viewer is from {_save_label(generation)}")
        copies += [f"{path} ({_copy_status(root.store, path)})"
                   for path in _recovery_copies(node)]
    if not copies:
        return ""
    return (" Copies of earlier processing state were kept: " + "; ".join(copies)
            + ". Now " + ", ".join(current or ["no group has processing state"])
            + ". Only a complete copy from the save the other groups belong to can "
            "replace the 'viewer' group beside it; check that before relying on it, "
            "and keep a copy of the store first.")


def _refuse_unresolved(root, source: Path) -> None:
    """Refuse a store an earlier update left a note in (see _record_unresolved),
    or whose enclosing project holds one."""
    notes = [(str(name), root.store[str(name)])
             for name in sorted(root.store.listdir(root.path))
             if str(name).startswith(_UNRESOLVED_PREFIX)]
    project = _enclosing_project(source)
    if project is not None:
        notes += [(str(note), note.read_bytes())
                  for note in sorted(project.glob(f"{_UNRESOLVED_PREFIX}*"))]
    if notes:
        text = " ".join(f"[{name}] {content.decode('utf-8', 'replace').strip()}"
                        for name, content in notes)
        raise MinfluxZarrError(
            f"An earlier save of '{source.name}' could not be completed or undone, so "
            f"its processing state may be incomplete or not its own: {text} Once the "
            "processing state is recovered, remove the note to open the store.")


def _folder_marks(source: Path) -> tuple | None:
    """Identity and modification time of the store directory, of its
    ``datasets`` directory and of each project member.

    A rename inside a directory changes that directory's modification time,
    so installing a ``viewer`` group, or moving one back, changes these; a
    replaced store changes the identity. None if *source* is gone.
    """
    marks = []
    for path in (source, source / "datasets"):
        try:
            info = os.lstat(path)
        except (FileNotFoundError, NotADirectoryError):     # a package has no datasets
            if path == source:
                return None
            continue
        marks.append((path.name, info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size))
    if os.path.isdir(source / "datasets"):
        for member in sorted(os.listdir(source / "datasets")):
            try:
                info = os.lstat(source / "datasets" / member)
            except FileNotFoundError:
                continue
            marks.append((member, info.st_dev, info.st_ino, info.st_mtime_ns, 0))
    return tuple(marks)


def _read_consistently(source: Path, read):
    """Return *read*(root) from a read during which the store did not change.

    Another program can install a processing-only update while the store is
    read, or begin one and roll it back. Every processing group read must
    belong to one save (see _ReadCheck), and the store directory and its
    project members must keep their identity and modification time from
    before the read to after it (see _folder_marks). Otherwise the store is
    read again after a short wait. A store whose groups still disagree while
    nothing changes holds parts of different saves and is refused, naming any
    kept copies, as is a store holding a note from an update that could not
    be completed or undone.
    """
    problem: Exception | None = None
    changed = False
    for delay in (*_READ_RETRY_DELAYS, None):
        before = _folder_marks(source)
        try:
            root = _open_root(source)
            _refuse_unresolved(root, source)
            result = read(root)
        except _ReadRaced as exc:
            problem = exc
        except (KeyError, OSError, ValueError) as exc:
            if _folder_marks(source) == before:
                raise
            problem = exc
        else:
            if _folder_marks(source) == before:
                return result
            problem = None
        changed = _folder_marks(source) != before
        if delay is not None:
            time.sleep(delay)
    if isinstance(problem, _ReadRaced) and not changed:
        raise MinfluxZarrError(
            f"'{source.name}' holds processing state from different saves or from an "
            f"incomplete save ({problem}); an earlier processing-only update may have "
            f"been interrupted.{_copies_report(_open_root(source))} Raw data are "
            "unaffected.") from problem
    raise MinfluxZarrError(
        f"'{source.name}' changed while it was being read, "
        f"{len(_READ_RETRY_DELAYS) + 1} times in a row; another program may be "
        "saving it. Open it again once that save has finished.") from problem


def _open_root(source: Path):
    """Open a store root, whether it is a directory or a sealed package.

    Both loaders go through this: the GUI opens a ``.zarr`` via
    :func:`load_minflux_zarr_project` (so a multi-dataset acquisition comes back
    as an overlay) while scripts often call :func:`load_minflux_zarr`, and a
    sealed package has to work through either.
    """
    zarr, _Blosc = _zarr_modules()
    if source.is_file() and not is_zipped_store(source):
        # A sealed store that lost its compound name is still one when the
        # archive holds a Zarr root (``core.open_resolution`` opens by content).
        from .format_sniff import zip_kind

        if zip_kind(source) == "zarr_zip":
            return zarr.open(store=zarr.ZipStore(str(source), mode="r"), mode="r")
    if source.is_file() and is_zipped_store(source):
        # Read-only: a sealed package cannot take a processing-only update.
        return zarr.open(store=zarr.ZipStore(str(source), mode="r"), mode="r")
    if not source.is_dir():
        raise MinfluxZarrError(
            f"Zarr dataset must be a directory or a sealed {ZIP_SUFFIX} "
            f"package: '{source.name}'.")
    return zarr.open(str(source), mode="r")


def load_minflux_zarr_project(
    path: str | Path,
    prefs: dict | None = None,
) -> LoadedMinfluxZarrProject:
    """Load either a single dataset store or a multi-dataset project bundle."""
    zarr, _Blosc = _zarr_modules()
    source = Path(path).resolve()
    root = _open_root(source)
    marker = root.attrs.get(FORMAT_ATTR)
    if marker == FORMAT_ID:
        ds = load_minflux_zarr(source, prefs=prefs)
        rois = list(ds.metadata.get("minflux_viewer_roi_records") or [])
        images = list(ds.metadata.get("minflux_viewer_images") or [])
        manifest = {
            "name": source.stem,
            "is_overlay": False,
            "datasets": [{"id": "d000000", "name": ds.name, "order": 1}],
        }
        return LoadedMinfluxZarrProject([ds], manifest, rois, images, source)
    if marker != PROJECT_FORMAT_ID:
        raise MinfluxZarrError(
            "This is not a MINFLUX Viewer Zarr dataset or project "
            "(format marker missing)."
        )
    version = str(root.attrs.get(SCHEMA_ATTR, ""))
    try:
        major = int(version.split(".", 1)[0])
    except (TypeError, ValueError):
        raise MinfluxZarrError(f"Invalid MINFLUX Viewer project schema: {version!r}") from None
    if major != 1:
        raise MinfluxZarrError(
            f"Unsupported MINFLUX Viewer project schema {version!r}; this build supports 1.x."
        )
    return _read_consistently(
        source, lambda node: _project_from_root(node, source, prefs, version))


def _project_from_root(root, source: Path, prefs: dict | None,
                       version: str) -> LoadedMinfluxZarrProject:
    """Read a project whose manifest, members, images and ROIs are one save."""
    check = _ReadCheck()
    if "viewer" not in root:
        if _recovery_copies(root):
            raise _ReadRaced("the project manifest group is missing, but copies of it were kept")
        raise MinfluxZarrError("MINFLUX Viewer project has no viewer manifest.")
    viewer = root["viewer"]
    check.see(_fresh_attrs(viewer).get(GENERATION_ATTR), viewer.path)
    manifest = _read_payload(viewer, "project", {}, check)
    if not isinstance(manifest, dict):
        raise MinfluxZarrError("MINFLUX Viewer project manifest must be a dictionary.")
    member_specs = list(manifest.get("datasets") or [])
    if not member_specs:
        raise MinfluxZarrError("MINFLUX Viewer project contains no datasets.")

    datasets = []
    by_id: dict[str, object] = {}
    for position, spec in enumerate(member_specs):
        dataset_id = str(spec.get("id") or "")
        if "datasets" not in root or dataset_id not in root["datasets"]:
            raise MinfluxZarrError(
                f"Project manifest lists dataset '{dataset_id}', but the store "
                f"has no such member.")
        child = source / "datasets" / dataset_id
        ds = _dataset_from_node(root["datasets"][dataset_id], source, prefs, check)
        saved_name = str(spec.get("name") or ds.name)
        ds.file.name = saved_name
        ds.file.folder = str(child)
        ds.file.recent_path = str(source)
        ds.metadata["minflux_viewer_project_path"] = str(source)
        ds.metadata["minflux_viewer_project_dataset_id"] = dataset_id
        ds.metadata["minflux_viewer_schema_version"] = version
        datasets.append(ds)
        by_id[dataset_id] = ds

    if bool(manifest.get("is_overlay")) and len(datasets) > 1:
        group_id = f"zarr:{source}"
        for position, (spec, ds) in enumerate(zip(member_specs, datasets)):
            ds.state["overlay_id"] = group_id
            ds.state["render_group_id"] = group_id
            ds.state["overlay_order"] = int(spec.get("order", position + 1))
            ds.metadata["overlay_id"] = group_id

    image_records = _read_payload(viewer, "images", [], check)
    roi_records = _read_payload(viewer, "rois", [], check)
    # Every group again, as stored now: a member read early may have been
    # replaced since by a later save.
    check.see(_fresh_attrs(viewer).get(GENERATION_ATTR), viewer.path)
    for spec in member_specs:
        member = root["datasets"][str(spec.get("id") or "")]
        check.see(_fresh_attrs(member["viewer"]).get(GENERATION_ATTR)
                  if "viewer" in member else None, f"{member.path}/viewer")
    images: list[dict] = []
    if isinstance(image_records, list):
        for record in image_records:
            item = dict(record)
            item["absolute_path"] = str(source / str(item.get("path") or ""))
            if is_zipped_store(source):
                item["package_path"] = str(source)
            images.append(item)
            dataset_id = item.get("dataset_id")
            if dataset_id in by_id:
                by_id[dataset_id].metadata.setdefault("minflux_viewer_images", []).append(item)

    rois = list(roi_records) if isinstance(roi_records, list) else []
    for record in rois:
        dataset_id = record.get("dataset_id") if isinstance(record, dict) else None
        if dataset_id in by_id:
            by_id[dataset_id].metadata.setdefault("minflux_viewer_roi_records", []).append(record)
    return LoadedMinfluxZarrProject(datasets, manifest, rois, images, source)
