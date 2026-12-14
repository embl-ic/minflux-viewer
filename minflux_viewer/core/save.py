"""
minflux_viewer.core.save
========================
Save a *processed* dataset.

Design (per project decision):

- The **data** is written as **canonical raw** values — the dataset's
  all-iteration ``mfx_raw`` reconstructed into an **m2410-style structured
  array** (Abberior layout: ``loc`` (N×3), ``dcr`` (N×2), flat ``itr``, …),
  *regardless of the original source/version*. It therefore loads back through
  the normal parser, which re-applies the same Z-dimensionality check — so
  dimensionality and calibration are reproduced, not baked in.
- For the ordinary structured/flat exports, **gating, calibration and filtering** live in a sidecar
  ``<stem>_viewer_metadata.json`` (tagged with :data:`METADATA_JSON_MARKER`), never in
  the data file. No ``ftr`` column is written; the saved filter specs rebuild
  the filter state on load.
- A dataset that already has a physical data file only needs the metadata
  sidecar (the raw data is already on disk). A dataset with no file (``.msr``
  extract, duplicate) also writes the data. The marked MINFLUX Viewer ``.zarr``
  format is the exception: it stores canonical raw data and processing state in
  separate groups inside one self-contained directory and writes no sidecar.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from . import formats as _formats
from . import overlay_save as _ov_save
from .acquisition_time import acquisition_metadata
from .file_transactions import atomic_file_writer, destination_locks, file_transaction

#: Tag identifying the metadata sidecar JSON (a dict; filter/data JSON are lists).
METADATA_JSON_MARKER = "minflux_viewer_metadata"
#: Sidecar block holding the source's native ``mfx/.zattrs`` (see build_metadata).
NATIVE_ACQUISITION_KEY = "native_acquisition"
#: ``ds.metadata`` key: where a record restored from a sidecar came from and on
#: what evidence (``matched_by``, ``verified``). Written into the sidecar block.
NATIVE_PROVENANCE_KEY = "native_acquisition_provenance"

#: Suffix of the processing-metadata file: ``<data stem>_viewer_metadata.json``.
#: It names the application, so a user meeting the file months later next to
#: their MINFLUX data can see what wrote it and what opens it.
#:
#: This is the **default**, and the intended seam for a future Preferences field
#: letting the user choose their own suffix. Nothing may pair a recipe to a
#: dataset by this name: discovery narrows the search, but identity is decided
#: by the payload (``core/metadata_match.py``), so a user-chosen suffix cannot
#: break the pairing and no history of past suffixes has to be remembered.
METADATA_SUFFIX = "viewer_metadata"

# Derived from the one registry (:mod:`minflux_viewer.core.formats`) so the
# writers, the save dialog, Preferences and the drag-and-drop router cannot
# disagree about which formats exist.
DATA_FORMATS = tuple(spec.key for spec in _formats.save_formats())
_EXT = {spec.key: spec.extensions[0] for spec in _formats.save_formats()}
#: Formats that only carry the **canonical raw** data (no processed snapshot).
_RAW_ONLY_FORMATS = _formats.raw_only_formats()
#: Formats that take a flat columns dict (rest take the structured mfx array).
#: ``.zarr`` is deliberately absent: it is the marked, self-contained
#: application store written by :mod:`minflux_viewer.core.minflux_zarr`, not a
#: bag of flat columns.
_COLUMN_FORMATS = {"csv"}
#: Derived attributes offered in a processed snapshot when "freeze derived" is on.
_DERIVED_FOR_SNAPSHOT = ("den", "siz", "dst", "spd", "dt", "dur", "len", "tim_trace")

#: Spatial vector bases that the parser split into _x/_y/_z components.
_VEC_BASES = {"loc": ("x", "y", "z"), "lnc": ("x", "y", "z"), "ext": ("x", "y", "z")}

#: Keys never written into the canonical raw data (filter mask + derived attrs).
_EXCLUDE_KEYS = {
    "ftr", "den", "siz", "dst", "dur", "len", "spd", "dt", "tim_trace", "idx",
    # `loc_id` is an internal cache: `loader._raw_loc_id` lazily writes it into
    # `mfx_raw` the first time anything groups raw rows by localization (applying
    # a filter is enough). Without this exclusion it was exported as though it
    # were acquisition data, so the columns in a saved file depended on what the
    # user had clicked beforehand and two saves of the same dataset differed.
    "loc_id",
}


# ---------------------------------------------------------------------------
# Sidecar discrimination
# ---------------------------------------------------------------------------
def is_metadata_json_payload(payload: Any) -> bool:
    """True for a metadata sidecar payload (a dict tagged with the marker)."""
    return isinstance(payload, dict) and METADATA_JSON_MARKER in payload


def is_metadata_json_file(path) -> bool:
    """True if *path* is a metadata sidecar written by :func:`save_processed`.

    *path* may be a :class:`~minflux_viewer.core.json_probe.JsonProbe`, so one
    bounded read serves every ``.json`` question of a routing decision. The
    marker is the first key the writer emits, so a sidecar is recognised from
    the prefix. A probe that cannot decide (see ``JsonProbe.conclusive``)
    answers no; ``formats.resolve_open`` deepens such a probe off the UI thread
    before it asks.
    """
    from .json_probe import as_probe

    try:
        probe = as_probe(path)
        if not probe.conclusive:
            return False
        # The marker as the first key decides at once (the writer's order);
        # elsewhere it yields to a wrapped localization array, which is data
        # (json_probe precedence) -- the same answer at any file size.
        return probe.marker_first or (bool(probe.has_key(METADATA_JSON_MARKER))
                                      and not probe.wraps_localizations)
    except (OSError, TypeError, ValueError):
        return False


def dataset_data_filename(ds) -> str | None:
    """The data file *ds* was loaded from, if it is still on disk.

    ``None`` for a dataset that has no file behind it -- a simulated one, a
    duplicate, an ``.msr`` extract, an analysis result. A sidecar then records
    no ``data_file``, which is honest: pairing falls back to the DID and the
    acquisition time, and claiming a filename that does not exist would make a
    later match point at nothing.
    """
    handle = getattr(ds, "file", None)
    name = str(getattr(handle, "name", "") or "")
    folder = str(getattr(handle, "folder", "") or "")
    if not name or not folder:
        # ⚠ No folder means the name cannot be verified, and an unverifiable
        # name must not be claimed: ``data_file`` is one of the three signals a
        # sidecar is matched on, so a name that is really just the dataset's
        # label would pair this recipe with any dataset that happens to share
        # it. A simulated dataset has file.name set and folder empty.
        return None
    return name if (Path(folder) / name).is_file() else None


def write_metadata_sidecar(ds, path, *, data_filename: str | None = None,
                           roi_records=None) -> Path:
    """Write only the processing recipe, to an explicit path.

    Separate from :func:`save_processed`'s metadata-only branch, which derives
    the path from the dataset's own folder -- that is right when a sidecar
    accompanies a file already on disk, and wrong when there is no such file:
    it would land in whatever the working directory happens to be.
    """
    output = Path(path)
    if output.suffix.lower() != ".json":
        output = output.with_suffix(".json")
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = build_metadata(ds, data_filename=data_filename, content="raw",
                             roi_records=roi_records)
    data_name = data_filename or dataset_data_filename(ds)
    data_target = output.parent / data_name if data_name else None
    protected = [metadata_sidecar_path(data_target)] if data_target is not None else []
    with file_transaction([output], protected=protected) as staged:
        if data_target is not None:
            _validate_shared_recipe(ds, data_target, "raw", include_output=True)
        staged[output].write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                                 encoding="utf-8")
    return output


def metadata_sidecar_path(data_path, *, suffix: str | None = None) -> Path:
    """The ``<stem>_viewer_metadata.json`` path that accompanies *data_path*.

    *suffix* overrides :data:`METADATA_SUFFIX` -- the hook a Preferences field
    will use. Only the suffix is variable: the ``<data stem>`` prefix is always
    kept, so the pair stays adjacent in a sorted folder and a search for the
    recipe of a given data file stays cheap.
    """
    p = Path(data_path)
    return p.with_name(f"{p.stem}_{suffix or METADATA_SUFFIX}.json")


def metadata_sidecar_candidates(data_path) -> tuple[Path, Path]:
    """Universal recipe first; old extension-bearing names are read-only compatibility."""
    path = Path(data_path)
    return (metadata_sidecar_path(path), path.with_name(f"{path.name}_{METADATA_SUFFIX}.json"))


def existing_metadata_sidecar_path(data_path) -> Path:
    """Find the universal recipe, with compatibility for earlier exports."""
    universal, legacy = metadata_sidecar_candidates(data_path)
    return universal if universal.exists() or not legacy.exists() else legacy


def _read_shared_recipe(path: Path) -> dict:
    try:
        meta = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid shared processing recipe '{path}': {error}") from error
    if not is_metadata_json_payload(meta):
        raise ValueError(f"Invalid shared processing recipe: {path}")
    return meta


def compatible_shared_recipe(ds, output: Path, content: str = "raw") -> bool:
    """Whether an existing universal recipe can serve another representation.

    Compare the recipe except its display name, filename binding and producer.
    This is recipe compatibility, not independent proof of acquisition identity.
    """
    recipe = metadata_sidecar_path(output)
    if not recipe.is_file():
        return False
    old = _read_shared_recipe(recipe)
    binding = old.get("data_stem") or (Path(old["data_file"]).stem if old.get("data_file") else None)
    if binding and str(binding).casefold() != output.stem.casefold():
        return False
    expected = build_metadata(ds, data_filename=output.name, content=content)
    ignored = {"name", "data_stem", "data_file", "generated_by"}
    return ({key: value for key, value in old.items() if key not in ignored}
            == {key: value for key, value in expected.items() if key not in ignored})


def _validate_shared_recipe(ds, output: Path, content: str, *,
                            filter_mode: str = "flag", include_output: bool = False) -> None:
    """Different acquisitions or raw/baked states cannot share one recipe stem."""
    checked = set()
    # Existing MSR recipes still need protection after withdrawing its writer.
    extensions = set(_EXT.values()) | set(_formats.spec_for("msr").extensions)
    for extension in extensions - {".zarr", ".zarr.zip"}:
        sibling = output.with_name(output.stem + extension)
        if (sibling == output and not include_output) or not sibling.is_file():
            continue
        recipe = existing_metadata_sidecar_path(sibling)
        if recipe in checked or not recipe.is_file():
            continue
        checked.add(recipe)
        meta = _read_shared_recipe(recipe)
        if meta.get("content", "raw") != content:
            raise ValueError("Raw and baked snapshots need different filename stems when sharing processing metadata.")
        did = ds.metadata.get("msr_dataset_did")
        if did and meta.get("msr_dataset_did") and str(did) != str(meta["msr_dataset_did"]):
            raise ValueError("Another acquisition already uses this processing-metadata stem; choose a different filename.")
        if content == "snapshot":
            original = (meta.get("calibration") or {}).get("baked_z_scaling_factor", 1.0)
            transform = ds.state.get("overlay_transform") or ds.state.get("render_transform_2d")
            if (float(original) != float(ds.cali.z_scaling_factor or 1.0)
                    or meta.get("transform_baked") != _sanitize(transform)
                    or meta.get("filter_specs_baked", []) != _sanitize(ds.state.get("filter_specs") or [])
                    or (meta.get("snapshot") or {}).get("filter_mode", "flag") != filter_mode):
                raise ValueError("Different baked processing states need different filename stems.")


# ---------------------------------------------------------------------------
# Canonical raw mfx reconstruction (Abberior / m2410 layout)
# ---------------------------------------------------------------------------
def dataset_to_mfx_array(ds, *, imspector_layout: bool = False) -> np.ndarray:
    """Recompose canonical raw records, allocating only the destination buffer."""
    fields, fill = _mfx_fields(ds)
    if imspector_layout:
        layout: list[tuple] = []
        for field in fields:
            name, dtype = field[:2]
            values = fill[name]
            if (name in _IMSPECTOR_BOOL_FIELDS and len(field) == 2
                    and np.dtype(dtype).kind in "iu" and np.isin(values[0], (0, 1)).all()):
                layout.append((name, np.bool_))
            elif name == "dcr" and len(field) == 2:
                layout.append((name, dtype, (1,)))
            else:
                layout.append(field)
        fields = layout
    n = len(next(iter(fill.values()))[0])
    arr = np.zeros(n, dtype=np.dtype(fields))
    for key, columns in fill.items():
        if len(columns) == 1:
            values = columns[0]
            arr[key] = values[:, None] if arr[key].ndim == 2 else values
        else:
            for index, values in enumerate(columns):
                arr[key][:, index] = values
    return arr


def _mfx_fields(ds):
    """Reconstruct the canonical raw ``mfx`` (all iterations) as an m2410-style
    structured array, recombining the split components back into vectors.

    ``loc_x/y/z → loc (N×3)``, ``lnc/ext`` likewise, ``dcr_0/dcr_1 → dcr (N×2)``;
    every other 1-D field is kept as a scalar column. ``itr`` stays flat, so the
    result loads through the normal m2410 path.

    Fields keep the **source's order** (the raw store's, which every reader
    fills in the file's own field order), a vector at the place of its first
    component: an Imspector m2410 source exports as ``vld, fnl, bot, eot, sta,
    tim, tid, gri, thi, sqi, itr, loc, lnc, eco, …``, as Imspector writes it.
    It used to be vectors first, then the rest alphabetically.
    """
    raw = getattr(ds, "mfx_raw", None)
    if raw is None or len(raw) == 0:
        # Datasets built directly from coordinates (build_localization_dataset,
        # flat-table re-import) have no raw store — fall back to the materialized
        # attr store, which carries the same split components.
        raw = ds.attr
    if raw is None or len(raw) == 0:
        raise ValueError("Dataset has no data to save.")
    # Never write the filter mask or recomputed-on-load derived attributes into
    # the canonical raw data — gating/derived state lives in the metadata recipe.
    keys = set(raw.keys()) - _EXCLUDE_KEYS
    n = 0
    for probe in ("loc_x", "itr", "vld", "tid"):
        v = raw.get(probe)
        if v is not None:
            n = len(np.asarray(v).ravel())
            break
    if n == 0:
        n = len(np.asarray(next(iter(raw.values()))).ravel())

    fields: list[tuple] = []
    fill: dict[str, tuple[np.ndarray, ...]] = {}
    vectors: dict[str, tuple] = {}          # base -> its field, placed below
    owner: dict[str, str] = {}              # component column -> its vector

    for base, sfx in _VEC_BASES.items():
        comps = [f"{base}_{s}" for s in sfx]
        if all(c in keys for c in comps):
            cols = [np.asarray(raw[c]).ravel() for c in comps]
            if all(c.size == n for c in cols):
                vectors[base] = (base, cols[0].dtype, (3,))
                fill[base] = tuple(cols)
                owner.update(dict.fromkeys(comps, base))

    if "dcr_0" in keys and "dcr_1" in keys:
        a = (np.asarray(raw["dcr_0"]).ravel(), np.asarray(raw["dcr_1"]).ravel())
        if all(value.size == n for value in a):
            vectors["dcr"] = ("dcr", np.result_type(*[value.dtype for value in a]), (2,))
            fill["dcr"] = a
            owner.update(dict.fromkeys(("dcr_0", "dcr_1", "dcr"), "dcr"))

    for key in (k for k in raw.keys() if k in keys):
        vector = owner.get(key)
        if vector is not None:
            if vector in vectors:
                fields.append(vectors.pop(vector))
            continue
        v = np.asarray(raw[key]).ravel()
        if v.ndim == 1 and v.size == n:
            fields.append((key, v.dtype))
            fill[key] = (v,)

    # The m2410 parser requires a flat 'itr'; coordinate-built datasets (attr
    # fallback) may lack itr/vld — synthesize a single-iteration, all-valid store.
    if "itr" not in fill:
        fields.append(("itr", np.int32))
        fill["itr"] = (np.zeros(n, dtype=np.int32),)
    if "vld" not in fill:
        fields.append(("vld", np.uint8))
        fill["vld"] = (np.ones(n, dtype=np.uint8),)

    return fields, {field[0]: fill[field[0]] for field in fields}


def dataset_to_mfx_columns(ds) -> dict[str, np.ndarray]:
    """Canonical flat columns without an intermediate structured row table."""
    fields, fill = _mfx_fields(ds)
    columns = {}
    for field in fields:
        name, dtype = field[:2]
        values = fill[name]
        if len(values) == 1:
            columns[name] = values[0]
        else:
            suffixes = _VEC_BASES[name] if name in _VEC_BASES else ("0", "1")
            for suffix, value in zip(suffixes, values):
                columns[f"{name}_{suffix}"] = value.astype(dtype, copy=False)
    return columns


#: m2410 flags Imspector writes as booleans. A MATLAB source loads ``logical``
#: as ``uint8``, and the raw array keeps each column's source dtype.
_IMSPECTOR_BOOL_FIELDS = ("vld", "fnl", "bot", "eot")


def imspector_npy_layout(mfx: np.ndarray) -> np.ndarray:
    """The raw array in the layout Imspector itself writes to an m2410 ``.npy``.

    Two details differ from the canonical array when it came from a ``.mat``
    file: the flags ``vld/fnl/bot/eot`` are 0/1 integers there, and a
    single-channel ``dcr`` is a 1-D column. Imspector writes the flags as
    ``bool`` and ``dcr`` as an N×k matrix (k = 1 or 2). Readers built against
    Imspector's files depend on both -- they select rows with ``a[a["vld"]]``,
    which a ``uint8`` column turns into integer indexing, and take
    ``a["dcr"][:, 0]``. Our m2410 parser reads either form, so this only widens
    who can read the file. Values are unchanged; a flag column holding anything
    other than 0/1 is left as it is.
    """
    fields = mfx.dtype.fields or {}
    descr: list[tuple] = []
    changed = False
    for name in mfx.dtype.names or ():
        dtype = fields[name][0]
        base, shape = dtype.base, dtype.shape
        if (name in _IMSPECTOR_BOOL_FIELDS and not shape and base.kind in "iu"
                and np.isin(mfx[name], (0, 1)).all()):
            descr.append((name, np.bool_))
            changed = True
        elif name == "dcr" and not shape:
            descr.append((name, base, (1,)))
            changed = True
        else:
            descr.append((name, base, shape) if shape else (name, base))
    if not changed:
        return mfx
    out = np.empty(mfx.shape, dtype=descr)
    for name in mfx.dtype.names or ():
        values = mfx[name]
        out[name] = values[:, None] if name == "dcr" and values.ndim == 1 else values
    return out


# ---------------------------------------------------------------------------
# Flat columns (CSV) and the processed snapshot
# ---------------------------------------------------------------------------
def flatten_mfx_array(mfx: np.ndarray) -> dict[str, np.ndarray]:
    """Structured ``mfx`` → ``{column: 1-D array}``, splitting vector fields with
    the loader-recognized suffixes (``loc → loc_x/loc_y/loc_z``,
    ``dcr → dcr_0/dcr_1``) so a flat CSV/columns export reloads with no new parser.
    The split/join convention here is the inverse of :func:`dataset_to_mfx_array`.
    """
    cols: dict[str, np.ndarray] = {}
    for name in mfx.dtype.names:
        v = np.asarray(mfx[name])
        if v.ndim == 1:
            cols[name] = v
            continue
        k = v.shape[1]
        if name in _VEC_BASES and k == 3:
            sfx = _VEC_BASES[name]
        elif name == "dcr" and k == 2:
            sfx = ("0", "1")
        else:
            sfx = tuple(str(i) for i in range(k))
        for i, s in enumerate(sfx):
            cols[f"{name}_{s}"] = v[:, i]
    return cols


def columns_to_structured(columns: dict[str, np.ndarray]) -> np.ndarray:
    """A ``{column: 1-D array}`` dict → a flat structured array (one field each).
    Used so the .mat/.npy/.json writers can serialize a snapshot table."""
    if not columns:
        return np.zeros(0, dtype=np.dtype([("xnm", np.float64)]))
    n = len(np.asarray(next(iter(columns.values()))).ravel())
    dt = [(str(k), np.asarray(v).dtype) for k, v in columns.items()]
    arr = np.zeros(n, dtype=np.dtype(dt))
    for k, v in columns.items():
        arr[str(k)] = np.asarray(v).ravel()
    return arr


def columns_to_mfx_array(columns: dict[str, np.ndarray]) -> np.ndarray:
    """Recompose flat canonical columns into a structured m2410 ``mfx`` array.

    ``flatten_mfx_array`` is used by CSV/NPZ/Zarr exports.  The ordinary
    structured-array readers can consume ``loc``/``dcr`` vectors, but cannot
    infer those vectors from component columns on their own.  Keep this inverse
    next to the writer so Zarr (and any future flat-column reader) has one
    canonical recomposition rule.
    """
    if not columns:
        raise ValueError("The flat export contains no columns.")

    ordered = {str(k): np.asarray(v).ravel() for k, v in columns.items()}
    n = len(next(iter(ordered.values())))
    if any(values.size != n for values in ordered.values()):
        raise ValueError("Flat export columns do not have a common row count.")

    fields: list[tuple] = []
    fill: dict[str, np.ndarray] = {}
    used: set[str] = set()

    for base, suffixes in _VEC_BASES.items():
        names = [f"{base}_{suffix}" for suffix in suffixes]
        if all(name in ordered for name in names):
            values = [ordered[name] for name in names]
            fields.append((base, np.result_type(*[value.dtype for value in values]), (3,)))
            fill[base] = np.column_stack(values)
            used.update(names)

    dcr_names = ("dcr_0", "dcr_1")
    if all(name in ordered for name in dcr_names):
        values = [ordered[name] for name in dcr_names]
        fields.append(("dcr", np.result_type(*[value.dtype for value in values]), (2,)))
        fill["dcr"] = np.column_stack(values)
        used.update(dcr_names)

    for name, values in ordered.items():
        if name in used:
            continue
        fields.append((name, values.dtype))
        fill[name] = values

    arr = np.zeros(n, dtype=np.dtype(fields))
    for name, values in fill.items():
        arr[name] = values
    return arr


def build_snapshot_table(
    ds, *, include_attrs: bool = True, include_derived: bool = False,
    filter_mode: str = "flag", extra_columns: dict[str, np.ndarray] | None = None,
) -> tuple[dict[str, np.ndarray], int]:
    """Build the **processed snapshot** of the current view: the last-valid
    selection with Z scaling and transform baked into ``xnm/ynm/znm`` (canonical
    "baked XOR recipe" rule), the standard attributes, optionally frozen derived
    attributes, and the filter applied (rows dropped) or flagged (``ftr`` column).

    ``extra_columns`` are caller-computed 1-D values aligned to the last-valid
    rows (``ds.attr`` order); they are filtered with the other columns, and one
    of another length is left out.

    Returns ``(columns, rows_dropped)``. Coordinates are in nm.
    """
    from minflux_viewer.core.loader_raw_access import (
        last_valid_attr_values,
        mfx_filter_mask,
        mfx_get,
    )

    from . import overlay as _ov

    xnm = mfx_get(ds, "xnm", itr="last", vld_only=True)
    ynm = mfx_get(ds, "ynm", itr="last", vld_only=True)
    if xnm is None or ynm is None:
        raise ValueError("Dataset has no coordinates to snapshot.")
    xnm = np.asarray(xnm, dtype=float)
    ynm = np.asarray(ynm, dtype=float)
    znm = mfx_get(ds, "znm", itr="last", vld_only=True)
    znm = np.asarray(znm, dtype=float) if znm is not None else np.zeros_like(xnm)
    n = xnm.size

    # Bake the per-dataset display transform into the (already Z-scaled) coords.
    transform = ds.state.get("overlay_transform") or ds.state.get("render_transform_2d")
    pts = _ov.apply_display_transform_nm(np.column_stack([xnm, ynm, znm]), transform)
    cols: dict[str, np.ndarray] = {"xnm": pts[:, 0], "ynm": pts[:, 1], "znm": pts[:, 2]}

    raw = getattr(ds, "mfx_raw", None)
    source_keys = set(raw.keys()) if (raw is not None and len(raw)) else set(ds.attr.keys())
    if include_attrs:
        skip = _EXCLUDE_KEYS | {"loc_x", "loc_y", "loc_z", "itr", "vld"}
        for name in sorted(source_keys - skip):
            # cfr/efc at their measured iteration: at the last one they are 0/NaN.
            v = last_valid_attr_values(ds, name)
            if v is None:
                continue
            v = np.asarray(v)
            if v.ndim == 1 and v.size == n:
                cols[name] = v
    if include_derived:
        for name in _DERIVED_FOR_SNAPSHOT:
            v = mfx_get(ds, name, itr="last", vld_only=True)
            if v is None:
                # Local-density and plugin results can live only in ``derived``
                # while still aligning exactly to the materialized last-valid
                # rows. Include them in a frozen snapshot when that contract is
                # explicit from their length.
                candidate = ds.derived.get(name)
                if candidate is not None:
                    candidate = np.asarray(candidate)
                    if candidate.ndim == 1 and candidate.size == n:
                        v = candidate
            if v is None:
                continue
            v = np.asarray(v)
            if v.ndim == 1 and v.size == n:
                cols[name] = v
    for name, values in (extra_columns or {}).items():
        if values is None:
            continue
        v = np.asarray(values)
        if v.ndim == 1 and v.size == n:
            cols[name] = v

    rows_dropped = 0
    fm = mfx_filter_mask(ds, itr="last", vld_only=True)
    mask = np.asarray(fm[0], dtype=bool) if fm and fm[0] is not None else None
    if mask is not None and mask.size == n and not mask.all():
        if filter_mode == "apply":
            rows_dropped = int((~mask).sum())
            cols = {k: v[mask] for k, v in cols.items()}
        elif filter_mode == "flag":
            cols["ftr"] = mask
    elif filter_mode == "flag" and mask is not None and mask.size == n:
        cols["ftr"] = mask          # all-True ftr still records "nothing filtered"
    return cols, rows_dropped


# ---------------------------------------------------------------------------
# Metadata recipe
# ---------------------------------------------------------------------------
def _sanitize(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _sanitize(obj.tolist())
    if isinstance(obj, np.generic):
        return _sanitize(obj.item())
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def roi_records_to_json(records) -> list[dict]:
    """ROI records as plain JSON dicts.

    One representation shared by the Zarr v2 store, the OME-Zarr v3 package and
    this sidecar, so a ROI means the same thing wherever it is written.
    """
    import dataclasses as _dc

    out = []
    for record in records or ():
        if _dc.is_dataclass(record) and not isinstance(record, type):
            out.append(_sanitize(_dc.asdict(record)))
        elif isinstance(record, dict):
            out.append(_sanitize(record))
        else:
            raise TypeError(f"Unsupported ROI record type: {type(record).__name__}")
    return out


def build_metadata(ds, *, data_filename: str | None = None,
                   content: str = "raw", snapshot: dict | None = None,
                   roi_records=None, overlay: dict | None = None) -> dict:
    """Build the processing-recipe sidecar: source, gating, calibration, filters.

    For ``content="raw"`` (default) nothing is baked — ``z_scaling_factor``/``transform``/
    ``filters`` are recorded so reload reproduces the processed state. For
    ``content="snapshot"`` the data file already has Z scaling factor + transform + filter
    baked in, so the **applied** ``z_scaling_factor`` is pinned to ``1.0`` and ``transform``/
    ``filters`` are cleared (the baked-XOR-recipe rule); the original values are
    kept under ``*_baked`` keys for provenance only.
    """
    from .. import __app_name__, __version__

    md = ds.metadata
    transform = ds.state.get("overlay_transform") or ds.state.get("render_transform_2d")
    z_scaling_factor = float(getattr(ds.cali, "z_scaling_factor", 1.0) or 1.0)
    filters = ds.state.get("filter_specs") or []
    meta = {
        METADATA_JSON_MARKER: 1,
        "generated_by": {
            "name": __app_name__, "version": __version__,
            "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        },
        "content": content,
        "name": getattr(ds, "name", None),
        "data_stem": Path(data_filename).stem if data_filename else None,
        "original_source_version": md.get("source_version"),
        "source_format": md.get("source_format"),
        # Identity, so a sidecar handed over on its own can find the dataset it
        # came from (core/metadata_match.py). The DID is Imspector's per-run
        # UUID, and a .mat/.npy/.csv/.json data file cannot carry it -- this
        # sidecar is the only route by which it reaches such a dataset. Written
        # only when known, so it never claims an identity the source lacked.
        **({"msr_dataset_did": str(md["msr_dataset_did"])}
           if md.get("msr_dataset_did") else {}),
        # When the instrument recorded the run. A provenance fact, so it is
        # carried on BOTH raw and snapshot content — unlike z_scaling_factor/transform/
        # filters, there is nothing here to bake, hence nothing to un-bake.
        "acquisition": acquisition_metadata(ds),
        "gating": {
            "iteration_load_mode": md.get("iteration_load_mode"),
            "includes_invalid": bool(md.get("includes_invalid", False)),
        },
        "calibration": {
            "z_scaling_factor": z_scaling_factor,
            "z_scaling_factor_provenance": ds.z_scaling_factor_provenance,
        },
        "transform": transform,
        "filters": filters,
        # ROIs are selections over the data, not a transformation of it, so they
        # are carried on snapshot content too — a baked export still has the
        # same regions marked on it.
        "rois": roi_records_to_json(
            roi_records if roi_records is not None
            else ds.metadata.get("minflux_viewer_roi_records")),
    }
    # Imspector's own record of the acquisition (every thread's sequence,
    # detectors, lasers, version, scan range) -- what the .msr and the Viewer
    # Zarr carry with the data, and what .mat/.npy/.json can only carry here.
    # Written only when the dataset has it; nothing is reconstructed. Provenance
    # like the acquisition date, so on raw and snapshot content alike.
    native = md.get("native_zarr_mfx_attrs")
    if isinstance(native, dict) and native:
        block: dict = {"mfx_attrs": native}
        if isinstance(md.get("native_zarr_root_attrs"), dict):
            block["root_attrs"] = md["native_zarr_root_attrs"]
        provenance = md.get(NATIVE_PROVENANCE_KEY)
        if isinstance(provenance, dict) and provenance:
            block["provenance"] = provenance      # e.g. matched by file name only
        meta[NATIVE_ACQUISITION_KEY] = block
    from .reference_metadata import reference_metadata

    reference = reference_metadata(ds)
    if reference:
        meta["reference_beads"] = reference
    # One-dataset-per-file formats cannot hold an overlay, so a saved group is
    # several files made a set again by this block: the siblings named by
    # FILENAME, so the folder can be moved or renamed as a whole. An addition to
    # the sidecar -- a reader that does not know the key ignores it, and
    # identity still comes from the same three signals.
    if overlay:
        meta[_ov_save.OVERLAY_KEY] = overlay
    if content == "snapshot":
        # Everything is baked into the data; reload must NOT re-apply it.
        meta["calibration"]["z_scaling_factor"] = 1.0
        meta["calibration"]["baked_z_scaling_factor"] = z_scaling_factor
        meta["transform"] = None
        meta["transform_baked"] = transform
        meta["filters"] = []
        meta["filter_specs_baked"] = filters
        if snapshot:
            meta["snapshot"] = snapshot
    return _sanitize(meta)


# ---------------------------------------------------------------------------
# Data writers (Abberior-style structured mfx)
# ---------------------------------------------------------------------------
@atomic_file_writer
def _write_mat(path: Path, mfx: np.ndarray, *, root: str = "mfx") -> None:
    _write_mat_fields(path, {name: mfx[name] for name in mfx.dtype.names}, root=root)


def _write_mat_fields(path: Path, fields: dict, *, root: str = "mfx") -> None:
    from scipy.io import savemat

    from .. import __app_name__, __version__

    # A single MATLAB struct with length-N array fields (Abberior 'data_new'
    # layout) — NOT a length-N struct array (which a structured ndarray becomes).
    savemat(str(path), {str(root): fields}, do_compression=True, long_field_names=True)
    # Level 5 reserves the first 116 bytes for descriptive text. Keep the
    # remaining header and compressed measurement payload exactly as written.
    description = (
        f"MATLAB 5.0 MAT-file, Generated by: {__app_name__} {__version__}, "
        f"Created on: {datetime.now().astimezone().isoformat(timespec='seconds')}"
    )
    with path.open("r+b") as handle:
        handle.write(description.encode("ascii")[:116].ljust(116, b" "))


@atomic_file_writer
def _write_npy(path: Path, mfx: np.ndarray) -> None:
    np.save(str(path), mfx, allow_pickle=False)


@atomic_file_writer
def _write_json(path: Path, mfx: np.ndarray) -> None:
    _write_json_fields(path, {key: (mfx[key],) for key in mfx.dtype.names})


def _json_values(values: np.ndarray) -> list:
    """Convert one bounded numeric chunk; JSON null represents non-finite data."""
    values = np.asarray(values)
    if values.dtype.kind in "fc" and not np.isfinite(values).all():
        plain = values.astype(object)
        plain[~np.isfinite(values)] = None
        return plain.tolist()
    return values.tolist()


def _write_json_fields(path: Path, fields: dict[str, tuple[np.ndarray, ...]]) -> None:
    names = list(fields)
    n = len(next(iter(fields.values()))[0]) if names else 0
    with path.open("w", encoding="utf-8") as handle:
        handle.write("[")
        for start in range(0, n, 4096):
            stop = min(start + 4096, n)
            columns = [
                _json_values(parts[0][start:stop] if len(parts) == 1 else
                             np.column_stack([part[start:stop] for part in parts]))
                for parts in fields.values()
            ]
            chunk = [dict(zip(names, row)) for row in zip(*columns)]
            if start:
                handle.write(",")
            encoded = json.dumps(chunk, ensure_ascii=False, separators=(",", ":"),
                                 allow_nan=False)
            handle.write(encoded[1:-1])
        handle.write("]")


_WRITERS = {"mat": _write_mat, "npy": _write_npy, "json": _write_json}


# --- flat-columns writers (CSV) --------------------------------------------
@atomic_file_writer
def _write_csv(path: Path, columns: dict[str, np.ndarray]) -> None:
    names = list(columns)
    if not names:
        path.write_text("", encoding="utf-8")
        return
    arrays = {name: np.asarray(columns[name]) for name in names}
    if any(values.ndim != 1 for values in arrays.values()):
        raise ValueError("CSV columns must be one-dimensional.")
    n = len(arrays[names[0]])
    if any(len(values) != n for values in arrays.values()):
        raise ValueError("CSV columns must align with the export rows.")
    if all(values.dtype.kind in "biuf" for values in arrays.values()):
        # Numeric canonical exports are common and can be written much faster
        # in bounded chunks than one csv.writer call per row.  Per-column
        # formats keep integer/bool fields textual-exact while floats retain
        # enough precision for a lossless reload.
        formats = [
            "%d" if np.issubdtype(arrays[name].dtype, np.integer) or
            np.issubdtype(arrays[name].dtype, np.bool_) else "%.17g"
            for name in names
        ]
        with path.open("w", encoding="utf-8", newline="") as handle:
            csv.writer(handle, lineterminator="\n").writerow(names)
            for start in range(0, n, 100_000):
                stop = min(start + 100_000, n)
                # A homogeneous matrix promotes mixed int/float to float64 and
                # rounds IDs above 2**53 before formatting. Structured records
                # preserve every column's dtype with the same bounded payload.
                matrix = np.empty(stop - start, dtype=[
                    (name, arrays[name].dtype) for name in names])
                for name in names:
                    matrix[name] = arrays[name][start:stop]
                np.savetxt(handle, matrix, delimiter=",", fmt=formats)
        return
    # Keep integer/bool columns textual-exact.  The previous float conversion
    # made CSV a lossy format for large integer identifiers and timestamps.
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(names)
        n = len(arrays[names[0]])
        values = arrays
        for row_idx in range(n):
            row = []
            for name in names:
                value = values[name][row_idx]
                row.append(value.item() if isinstance(value, np.generic) else value)
            writer.writerow(row)


def spreadsheet_export_columns(ds) -> dict[str, np.ndarray]:
    """Return selectable columns for a processed spreadsheet export.

    The table uses the current filtered, last-valid view. Coordinates are
    Z scaling factor/overlay-transform aware and expressed in nanometres.
    """
    from minflux_viewer.core.loader_raw_access import mfx_filter_mask, mfx_get

    columns, _dropped = build_snapshot_table(
        ds,
        include_attrs=True,
        include_derived=True,
        filter_mode="apply",
    )
    full_n = np.asarray(mfx_get(ds, "xnm", itr="last", vld_only=True)).size
    fm = mfx_filter_mask(ds, itr="last", vld_only=True)
    mask = np.asarray(fm[0], dtype=bool) if fm and fm[0] is not None else None
    for name in ("itr", "vld", "idx"):
        values = mfx_get(ds, name, itr="last", vld_only=True)
        if values is None:
            continue
        values = np.asarray(values)
        if values.ndim != 1 or values.size != full_n:
            continue
        if mask is not None and mask.size == full_n:
            values = values[mask]
        expected_n = len(next(iter(columns.values()))) if columns else values.size
        if values.size == expected_n:
            columns[name] = values
    return columns


def decode_csv_separator(value: str) -> str:
    """Decode a user-entered CSV delimiter (including the literal ``\\t``)."""
    text = str(value)
    separator = "\t" if text == r"\t" else text
    if len(separator) != 1 or separator in {"\r", "\n"}:
        raise ValueError("The separator must be one character (or \\t for a tab).")
    return separator


def write_spreadsheet_csv(
    ds,
    path: str | Path,
    *,
    column_headers: list[tuple[str, str]],
    separator: str = ",",
) -> Path:
    """Write selected processed attributes with editable column headers."""
    delimiter = decode_csv_separator(separator)
    if not column_headers:
        raise ValueError("Select at least one attribute to export.")

    columns = spreadsheet_export_columns(ds)
    selected: list[tuple[str, str, np.ndarray]] = []
    n_rows: int | None = None
    for attribute, header in column_headers:
        name = str(attribute)
        label = str(header).strip()
        if name not in columns:
            raise ValueError(f"Attribute {name!r} is not available for export.")
        if not label:
            raise ValueError(f"The header for {name!r} cannot be empty.")
        values = np.asarray(columns[name])
        if values.ndim != 1:
            raise ValueError(f"Attribute {name!r} is not a one-dimensional column.")
        if n_rows is None:
            n_rows = values.size
        elif values.size != n_rows:
            raise ValueError(f"Attribute {name!r} does not align with the export rows.")
        selected.append((name, label, values))

    output = Path(path)
    if output.suffix.lower() != ".csv":
        output = output.with_suffix(".csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    sidecar = existing_metadata_sidecar_path(output)
    with file_transaction([output], protected=[sidecar]) as staged, staged[output].open("w", encoding="utf-8", newline="") as handle:
        if sidecar.exists():
            raise ValueError(f"An existing processing recipe would become stale: {sidecar}. Choose another CSV filename.")
        writer = csv.writer(handle, delimiter=delimiter, lineterminator="\n")
        writer.writerow([header for _name, header, _values in selected])
        for row_idx in range(n_rows or 0):
            row = []
            for _name, _header, values in selected:
                value = values[row_idx]
                row.append(value.item() if isinstance(value, np.generic) else value)
            writer.writerow(row)
    return output


def _write_columns(fmt: str, path: Path, columns: dict[str, np.ndarray]) -> None:
    """Write a flat columns dict in *fmt*. Structured formats (.mat/.npy/.json)
    serialize a structured array built from the columns; .csv takes the
    columns directly. ``.zarr`` never reaches here — see ``_COLUMN_FORMATS``."""
    if fmt == "csv":
        _write_csv(path, columns)
    elif fmt in _WRITERS:
        _WRITERS[fmt](path, columns_to_structured(columns))
    else:
        raise ValueError(f"Unsupported data format: {fmt!r}")


def write_raw_array(
    path: str | Path,
    fmt: str,
    array: np.ndarray,
    *,
    root: str = "mfx",
) -> Path:
    """Write one structured raw component using the canonical save writers.

    ``mfx`` arrays passed to this helper must already be canonical flat m2410
    arrays.  The MSR reader uses this for the optional MBM companion, which is
    a separate structured component and therefore is not normalized as mfx.
    Keeping this small public adapter prevents the plugin from maintaining a
    second set of MATLAB/NumPy/JSON/CSV/Zarr serializers.

    ``root`` affects MATLAB only (for example ``"mbm"`` for an MBM companion);
    column formats remain flat by design.
    """
    fmt = str(fmt).lower().lstrip(".")
    if fmt not in _EXT:
        raise ValueError(f"Unsupported data format: {fmt!r}")
    if fmt in {"msr", "zarr"}:
        raise ValueError(
            f"The .{fmt} format must be written from a dataset so acquisition, "
            "MBM/search metadata and processing state are preserved."
        )

    arr = np.asarray(array)
    if arr.dtype.names is None:
        raise ValueError("Raw export components must be one-dimensional structured arrays.")
    if arr.ndim != 1:
        raise ValueError(f"Raw export components must be one-dimensional; got shape {arr.shape}.")

    output = Path(path).with_suffix(_EXT[fmt])
    output.parent.mkdir(parents=True, exist_ok=True)
    if fmt in _COLUMN_FORMATS:
        _write_columns(fmt, output, flatten_mfx_array(arr))
    elif fmt == "mat":
        _write_mat(output, arr, root=root)
    elif fmt == "npy":
        _write_npy(output, arr)
    elif fmt == "json":
        _write_json(output, arr)
    else:  # pragma: no cover - guarded by _EXT above
        raise ValueError(f"Unsupported raw export format: {fmt!r}")
    return output


# --- Picasso localization HDF5 ---------------------------------------------
def _scale_precision_to_nm(values: np.ndarray) -> np.ndarray:
    """Conservatively infer metres vs nanometres for precision-like columns."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    finite = np.abs(arr[np.isfinite(arr)])
    median = float(np.median(finite)) if finite.size else 1.0
    return arr * (1.0e9 if median < 1.0e-3 else 1.0)


def _first_column(columns: dict[str, np.ndarray], names: tuple[str, ...]) -> np.ndarray | None:
    for name in names:
        value = columns.get(name)
        if value is not None:
            return np.asarray(value).ravel()
    return None


def _picasso_precision_nm(columns: dict[str, np.ndarray], axis: str, n: int) -> np.ndarray:
    if axis == "x":
        names = ("lpx_nm", "precision_x_nm", "sigma_x_nm", "sx_nm", "loc_precision_x")
    elif axis == "y":
        names = ("lpy_nm", "precision_y_nm", "sigma_y_nm", "sy_nm", "loc_precision_y")
    else:
        names = ("lpz_nm", "precision_z_nm", "sigma_z_nm", "sz_nm", "loc_precision_z")
    values = _first_column(columns, names)
    if values is None and axis in {"x", "y"}:
        values = _first_column(columns, ("loc_precision_xy", "precision_xy_nm", "sigma_xy_nm"))
    if values is None:
        return np.ones(n, dtype=np.float64)
    arr = _scale_precision_to_nm(values)
    if arr.size != n:
        return np.ones(n, dtype=np.float64)
    arr[~np.isfinite(arr) | (arr <= 0.0)] = 1.0
    return arr


def _picasso_frame(columns: dict[str, np.ndarray], n: int) -> np.ndarray:
    tim = columns.get("tim")
    if tim is not None:
        t = np.asarray(tim, dtype=np.float64).ravel()
        if t.size == n and np.any(np.isfinite(t)):
            order = np.argsort(np.where(np.isfinite(t), t, np.inf), kind="stable")
            frame = np.empty(n, dtype=np.uint64)
            frame[order] = np.arange(n, dtype=np.uint64)
            return frame
    return np.arange(n, dtype=np.uint64)


def _yaml_scalar(value: Any) -> str:
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _write_simple_yaml_documents(path: Path, docs: list[dict[str, Any]]) -> None:
    chunks = []
    for doc in docs:
        lines = ["---"]
        for key, value in doc.items():
            lines.append(f"{key}: {_yaml_scalar(_sanitize(value))}")
        chunks.append("\n".join(lines))
    path.write_text("\n".join(chunks) + "\n", encoding="utf-8")


#: Snapshot column holding :func:`~minflux_viewer.core.mfx_sequence.localization_photon_counts`.
_PICASSO_LOC_PHOTONS = "__localization_photons"
#: Picasso ``photons`` sources, in order of preference, with the label the YAML records.
_PICASSO_PHOTON_SOURCES = (
    ("photons", "photons column of the source table"),
    (_PICASSO_LOC_PHOTONS, "eco summed over the final-scale iterations"),
    ("eco", "eco of the last valid iteration"),
)


def _write_picasso_hdf5(
    ds,
    path: str | Path,
    *,
    pixel_size_nm: float = 1.0,
) -> list[Path]:
    """Write the active, filtered dataset as a Picasso Render localization file.

    Picasso expects an HDF5 table at ``/locs`` plus a same-stem ``.yaml`` sidecar.
    The x/y columns are in camera pixels, while z is in nm. For MINFLUX data we
    define a virtual camera pixel size (default 1 nm), shift x/y to a positive
    field-of-view origin, and record the original nm origin in the YAML sidecar.
    """
    import h5py

    pixel_size_nm = float(pixel_size_nm)
    if not np.isfinite(pixel_size_nm) or pixel_size_nm <= 0.0:
        raise ValueError("pixel_size_nm must be a positive finite value")

    from .mfx_sequence import localization_photon_counts

    columns, _dropped = build_snapshot_table(
        ds, include_attrs=True, include_derived=False, filter_mode="apply",
        extra_columns={_PICASSO_LOC_PHOTONS: localization_photon_counts(ds)},
    )
    xnm = np.asarray(columns.get("xnm"), dtype=np.float64).ravel()
    ynm = np.asarray(columns.get("ynm"), dtype=np.float64).ravel()
    znm = np.asarray(columns.get("znm", np.zeros_like(xnm)), dtype=np.float64).ravel()
    finite = np.isfinite(xnm) & np.isfinite(ynm) & np.isfinite(znm)
    if not np.any(finite):
        raise ValueError("No finite localizations to export.")
    xnm, ynm, znm = xnm[finite], ynm[finite], znm[finite]
    n = xnm.size

    x0 = float(np.min(xnm))
    y0 = float(np.min(ynm))
    x_px = (xnm - x0) / pixel_size_nm
    y_px = (ynm - y0) / pixel_size_nm
    width = int(np.ceil(float(np.max(x_px))) + 1)
    height = int(np.ceil(float(np.max(y_px))) + 1)
    width = max(width, 1)
    height = max(height, 1)
    from .dataset_kind import is_3d as dataset_is_3d
    is_3d = bool(dataset_is_3d(ds))

    lpx = _picasso_precision_nm(columns, "x", len(finite))[finite] / pixel_size_nm
    lpy = _picasso_precision_nm(columns, "y", len(finite))[finite] / pixel_size_nm
    lpz = _picasso_precision_nm(columns, "z", len(finite))[finite]
    # Picasso's photons/bg are photon COUNTS. A MINFLUX localization's count is
    # eco summed over its final-scale iterations (the last iteration alone is
    # only the axial step of a 3-D sequence); efo and fbg are rates (Hz) and are
    # never written as counts. Which source was used goes into the YAML.
    photons_out = np.ones(n, dtype=np.float64)
    photon_source = "not available (1 per localization)"
    for name, label in _PICASSO_PHOTON_SOURCES:
        values = _first_column(columns, (name,))
        if values is not None and values.size == len(finite):
            photons_out = np.asarray(values, dtype=np.float64)[finite]
            photons_out[~np.isfinite(photons_out) | (photons_out < 0.0)] = 0.0
            photon_source = label
            break
    bg = _first_column(columns, ("bg",))
    if bg is None or bg.size != len(finite):
        bg_out = np.zeros(n, dtype=np.float64)
        bg_source = "not available (0)"
    else:
        bg_out = np.asarray(bg, dtype=np.float64)[finite]
        bg_source = "bg column of the source table"
    bg_out[~np.isfinite(bg_out) | (bg_out < 0.0)] = 0.0
    tid = _first_column(columns, ("tid",))
    group = None if tid is None or tid.size != len(finite) else np.asarray(tid)[finite]

    fields = [
        ("frame", np.uint64),
        ("x", np.float32),
        ("y", np.float32),
        ("photons", np.float32),
        ("lpx", np.float32),
        ("lpy", np.float32),
        ("bg", np.float32),
    ]
    if is_3d:
        fields.extend([("z", np.float32), ("lpz", np.float32)])
    if group is not None:
        fields.append(("group", np.int64))
    locs = np.zeros(n, dtype=np.dtype(fields))
    locs["frame"] = _picasso_frame(columns, len(finite))[finite]
    locs["x"] = x_px.astype(np.float32)
    locs["y"] = y_px.astype(np.float32)
    locs["photons"] = photons_out.astype(np.float32)
    locs["lpx"] = lpx.astype(np.float32)
    locs["lpy"] = lpy.astype(np.float32)
    locs["bg"] = bg_out.astype(np.float32)
    if is_3d:
        locs["z"] = znm.astype(np.float32)
        locs["lpz"] = lpz.astype(np.float32)
    if group is not None:
        locs["group"] = group.astype(np.int64, copy=False)

    path = Path(path).with_suffix(".hdf5")
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(str(path), "w") as h5:
        h5.create_dataset("locs", data=locs)

    yaml_path = path.with_suffix(".yaml")
    _write_simple_yaml_documents(
        yaml_path,
        [{
            "Width": width,
            "Height": height,
            "Frames": int(np.max(locs["frame"])) + 1 if n else 1,
            "Pixelsize": pixel_size_nm,
            "Generated by": "MINFLUX Viewer Picasso HDF5 export",
            "Source dataset": getattr(ds, "name", ""),
            "MINFLUX Viewer x_origin_nm": x0,
            "MINFLUX Viewer y_origin_nm": y0,
            "MINFLUX Viewer z_unit": "nm",
            "MINFLUX Viewer photons": photon_source,
            "MINFLUX Viewer bg": bg_source,
        }],
    )
    return [path, yaml_path]


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def _save_processed(
    ds,
    *,
    data_path: str | Path | None = None,
    fmt: str | None = None,
    metadata_dir: str | Path | None = None,
    content: str = "raw",
    include: dict | None = None,
    filter_mode: str = "flag",
    related_datasets=None,
    roi_records=None,
    image_specs=None,
    project_name: str | None = None,
    zarr_overwrite: str = "replace",
    overlay: dict | None = None,
    log=None,
) -> list[Path]:
    """Save *ds* to file; returns the written paths.

    Parameters
    ----------
    data_path, fmt :
        Write the data file. ``fmt`` is one of :data:`DATA_FORMATS`. Omit
        ``data_path`` for a metadata-only save (file-backed raw already on disk).
    content :
        ``"raw"`` — canonical all-iteration ``mfx`` (m2410 layout); reloads and
        re-processes via the recipe. ``"snapshot"`` — the current view with Z scaling factor/
        transform/filter baked in (self-contained).
    include :
        ``{"attrs": bool, "derived": bool, "recipe": bool}`` (defaults
        True/False/True). ``recipe`` controls the ``_viewer_metadata.json`` sidecar.
    filter_mode :
        Snapshot only — ``"apply"`` drops filtered rows; ``"flag"`` keeps all and
        adds an ``ftr`` column.
    zarr_overwrite :
        Existing MINFLUX Viewer Zarr stores use ``"viewer"`` to update only
        processing/viewer groups after raw-data verification, ``"replace"`` to
        replace the complete store, or ``"error"`` to refuse overwriting.
    overlay :
        The ``overlay`` block for a member of a saved group
        (:mod:`minflux_viewer.core.overlay_save`), recorded in the sidecar so
        the set can be recognised again. Ignored by the self-contained formats,
        which hold every channel themselves.
    log :
        Optional ``log(message)`` callback.
    """
    include = include or {}
    inc_attrs = bool(include.get("attrs", True))
    inc_derived = bool(include.get("derived", False))
    inc_recipe = bool(include.get("recipe", True))
    written: list[Path] = []
    snapshot_meta: dict | None = None
    data_filename: str | None

    if data_path is not None:
        if fmt not in _EXT:
            raise ValueError(f"Unsupported data format: {fmt!r}")
        data_path = _formats.normalize_path(fmt, data_path)
        if fmt in _RAW_ONLY_FORMATS and content == "snapshot":
            raise ValueError(
                f"{_EXT[fmt]} stores canonical raw data plus separate processing state "
                "and cannot replace the raw acquisition with a baked snapshot — "
                "choose 'raw' content, or save the snapshot to another format.")
        if fmt == "zarr":
            # The new Zarr v2 format is one marked, self-contained dataset. It
            # intentionally does not use the old unmarked flat-column layout or
            # a sibling metadata JSON; the processing state lives inside it.
            from .minflux_zarr import write_minflux_zarr, write_minflux_zarr_project

            if zarr_overwrite not in {"viewer", "replace", "error"}:
                raise ValueError(f"Unsupported Zarr overwrite mode: {zarr_overwrite!r}")
            members = list(related_datasets or [ds])
            if len(members) > 1:
                data_path = write_minflux_zarr_project(
                    members,
                    data_path,
                    overwrite=zarr_overwrite != "error",
                    viewer_only=zarr_overwrite == "viewer",
                    roi_records=roi_records,
                    image_specs=image_specs,
                    name=project_name,
                )
            else:
                data_path = write_minflux_zarr(
                    members[0], data_path,
                    overwrite=zarr_overwrite != "error",
                    viewer_only=zarr_overwrite == "viewer",
                    roi_records=roi_records,
                    image_specs=image_specs,
                )
        elif fmt == "zarr_zip":
            # The same content as .zarr, sealed into one file. There is no
            # processing-only mode: a zip cannot replace a member, so saving
            # over a package always rewrites it (see write_minflux_zarr_package).
            from .minflux_zarr import write_minflux_zarr_package

            members = list(related_datasets or [ds])
            data_path = write_minflux_zarr_package(
                members if len(members) > 1 else members[0],
                data_path,
                overwrite=zarr_overwrite != "error",
                roi_records=roi_records,
                image_specs=image_specs,
                name=project_name,
            )
        elif content == "snapshot":
            columns, dropped = build_snapshot_table(
                ds, include_attrs=inc_attrs, include_derived=inc_derived,
                filter_mode=filter_mode)
            _write_columns(fmt, data_path, columns)
            snapshot_meta = {"filter_mode": filter_mode, "rows_dropped": dropped,
                             "n_rows": len(next(iter(columns.values()))) if columns else 0}
        elif fmt == "mat":
            fields, parts = _mfx_fields(ds)
            columns = {field[0]: (parts[field[0]][0] if len(parts[field[0]]) == 1 else
                                 np.column_stack(parts[field[0]]).astype(field[1], copy=False))
                       for field in fields}
            _write_mat_fields(data_path, columns)
        elif fmt == "csv":
            _write_csv(data_path, dataset_to_mfx_columns(ds))
        elif fmt == "json":
            fields, parts = _mfx_fields(ds)
            # Match the canonical structured writer's component casting.
            parts = {field[0]: tuple(value.astype(field[1], copy=False)
                                    for value in parts[field[0]]) for field in fields}
            _write_json_fields(data_path, parts)
        else:
            mfx = dataset_to_mfx_array(ds, imspector_layout=fmt == "npy")
            write_raw_array(data_path, fmt, mfx)
        written.append(data_path)
        if fmt in {"zarr", "zarr_zip"}:
            return written
        sidecar = metadata_sidecar_path(data_path)
        data_filename = data_path.name
    else:
        # Metadata-only (file-backed): sidecar next to the existing data file.
        name = getattr(ds.file, "name", "dataset") or "dataset"
        folder = Path(metadata_dir or getattr(ds.file, "folder", "") or ".")
        sidecar = metadata_sidecar_path(folder / name)
        data_filename = getattr(ds.file, "name", None)
        content = "raw"          # nothing baked when only the recipe is written

    if inc_recipe:
        sidecar.write_text(
            json.dumps(build_metadata(ds, data_filename=data_filename,
                                      content=content, snapshot=snapshot_meta,
                                      roi_records=roi_records, overlay=overlay),
                       indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        written.append(sidecar)
    return written


def write_picasso_hdf5(ds, path: str | Path, *, pixel_size_nm: float = 1.0) -> list[Path]:
    """Publish the Picasso table and its calibration YAML as one recoverable set."""
    output = Path(path).with_suffix(".hdf5")
    targets = [output, output.with_suffix(".yaml")]
    with file_transaction(targets) as staged:
        _write_picasso_hdf5(ds, staged[output], pixel_size_nm=pixel_size_nm)
    return targets


def save_processed(
    ds, *, data_path: str | Path | None = None, fmt: str | None = None,
    metadata_dir: str | Path | None = None, content: str = "raw",
    include: dict | None = None, filter_mode: str = "flag", related_datasets=None,
    roi_records=None, image_specs=None, project_name: str | None = None,
    zarr_overwrite: str = "replace", overlay: dict | None = None, log=None,
    preserve_recipe: bool = False,
) -> list[Path]:
    """Save canonical raw or a processed snapshot and optional processing recipe.

    Ordinary files and their requested recipe are fully prepared before replacing
    old outputs, with rollback on handled publication failure. Zarr retains its
    own validated store transaction. See ``_save_processed`` for format options.
    ``preserve_recipe`` reuses an existing compatible universal recipe unchanged
    when adding another representation, instead of replacing that recipe.
    """
    if data_path is not None and fmt == "msr":
        raise ValueError(_formats.spec_for("msr").blurb)
    options = dict(fmt=fmt, content=content, include=include, filter_mode=filter_mode,
                   related_datasets=related_datasets, roi_records=roi_records,
                   image_specs=image_specs, project_name=project_name,
                   zarr_overwrite=zarr_overwrite, overlay=overlay, log=log)
    if fmt in {"zarr", "zarr_zip"} and data_path is not None:
        return _save_processed(ds, data_path=data_path, metadata_dir=metadata_dir, **options)
    targets = []
    output = None
    if data_path is not None:
        if fmt not in _EXT:
            raise ValueError(f"Unsupported data format: {fmt!r}")
        output = _formats.normalize_path(fmt, data_path)
        targets.append(output)
        sidecar = metadata_sidecar_path(output)
    else:
        name = getattr(ds.file, "name", "dataset") or "dataset"
        folder = Path(metadata_dir or getattr(ds.file, "folder", "") or ".")
        sidecar = metadata_sidecar_path(folder / name)
    identity_path = output if output is not None else folder / name
    protected = [sidecar, *metadata_sidecar_candidates(identity_path)[1:]]
    with destination_locks([*targets, *protected]):
        recipe_requested = (include or {}).get("recipe", True)
        preserve = output is not None and preserve_recipe and recipe_requested and sidecar.exists()
        if preserve:
            assert output is not None
            if not compatible_shared_recipe(ds, output, content):
                raise ValueError(f"Existing shared processing recipe is incompatible: {sidecar}")
            options["include"] = {**(include or {}), "recipe": False}
        elif recipe_requested:
            targets.append(sidecar)
        if not targets:
            return []
        with file_transaction(targets, protected=protected) as staged:
            if recipe_requested:
                _validate_shared_recipe(ds, identity_path,
                                        "raw" if output is None or fmt in _RAW_ONLY_FORMATS else content,
                                        filter_mode=filter_mode, include_output=output is None)
            if output is not None and not recipe_requested and existing_metadata_sidecar_path(output).exists():
                raise ValueError(
                    f"An existing processing recipe would become stale: {sidecar}. "
                    "Include a new recipe or choose a different output filename.")
            _save_processed(ds, data_path=staged[output] if output is not None else None,
                            metadata_dir=staged[sidecar].parent if output is None else metadata_dir,
                            **options)
        return targets + ([sidecar] if preserve else [])
