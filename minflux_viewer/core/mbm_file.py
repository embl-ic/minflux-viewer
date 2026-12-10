"""Reading a **standalone MBM (beam-monitoring bead) companion file**.

``.mat`` / ``.npy`` / ``.json`` / ``.csv`` cannot hold a MINFLUX localization
dataset and its bead reference in one file, so the MSR reader writes the beads
beside the localizations as ``<stem>_mbm.<ext>``. Those companions were
unopenable: the ``.mat`` and ``.json`` were rejected as "not a MINFLUX dataset",
and the ``.npy`` loaded as an *empty* dataset because a bead table has no
``loc`` field.

A bead table is not localization data and must not be loaded as a dataset. This
module identifies one from its column names and reads it back into the model
``grd/mbm/points`` array (``gri`` / ``xyz`` metres / ``tim`` seconds / ``str``),
which is exactly what ``beads_drift.extract_bead_drift`` consumes -- so a
companion file opens the same **MBM info** window as *View mbm info...* on a
loaded dataset, with no localizations needed.

Qt-free; the router and the window sit on top.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .mbm_schema import POINTS_DTYPE

__all__ = [
    "MBM_REQUIRED_FIELDS",
    "is_mbm_points_fields",
    "is_mbm_points_file",
    "read_mbm_points",
    "read_mbm_companion",
]

#: Fields ``extract_bead_drift`` needs; ``str`` (PMT signal) is optional.
MBM_REQUIRED_FIELDS: frozenset[str] = frozenset({"gri", "tim"})
#: Accepted spellings of the bead position column.
_XYZ_VECTOR = "xyz"
_XYZ_COMPONENTS = ("xyz_0", "xyz_1", "xyz_2")
#: Names that mean the file is localization data, whatever else it carries.
#: ``gri`` also appears in an ``mfx`` table, so the absence of these is what
#: makes the identification safe.
_LOCALIZATION_MARKERS: frozenset[str] = frozenset({
    "itr", "vld", "loc", "loc_x", "loc_y", "loc_0", "loc_1", "xnm", "ynm",
    "efo", "cfr", "dcr", "dcr_0", "eco", "tid",
})
def is_mbm_points_fields(names) -> bool:
    """Whether a set of column names is a bead table and not localization data."""
    keys = {str(name).strip().lower() for name in names or ()}
    if not MBM_REQUIRED_FIELDS <= keys:
        return False
    has_xyz = _XYZ_VECTOR in keys or set(_XYZ_COMPONENTS) <= keys
    return has_xyz and not (keys & _LOCALIZATION_MARKERS)


# ---------------------------------------------------------------------------
# Bounded per-format classification
# ---------------------------------------------------------------------------

def _npy_field_names(path: Path) -> list[str]:
    """Field names from a ``.npy`` **header only** -- the array is not read."""
    from numpy.lib import format as npy_format

    with open(path, "rb") as handle:
        version = npy_format.read_magic(handle)
        if version[0] == 1:
            _shape, _order, dtype = npy_format.read_array_header_1_0(handle)
        else:
            _shape, _order, dtype = npy_format.read_array_header_2_0(handle)
    return list(dtype.names or ())


def _mat_struct_names(path: Path) -> list[str]:
    """Field names of a ``.mat`` bead struct, read without loading a big array.

    ``whosmat`` lists the variables from the header; only a variable actually
    named ``mbm`` is then loaded, and a bead struct is a few kilobytes.
    """
    from scipy.io import loadmat, whosmat
    from scipy.io.matlab import MatReadError

    try:
        variables = {str(name) for name, _shape, _cls in whosmat(str(path))}
        if "mbm" not in variables:
            return []
        value = loadmat(str(path), variable_names=["mbm"]).get("mbm")
    except (MatReadError, IndexError) as exc:
        # SciPy indexes past the end of a file shorter than a MAT header (a
        # small text file named .mat): that is "not a MAT file" too.
        raise ValueError("Invalid MAT bead-table header") from exc
    dtype = getattr(value, "dtype", None)
    return list(getattr(dtype, "names", None) or ())


def _json_prefix_names(path) -> list[str]:
    """Keys of the first record of a JSON array, from a bounded prefix read.

    String-aware (``core.json_probe``): a ``"}"`` inside a string value used to
    end the record early, so a bead table with such a value was not recognised.
    """
    from .json_probe import as_probe

    probe = as_probe(path)
    return list(probe.keys) if probe.top == "array" else []


def _csv_header(path: Path) -> tuple[list[str], str]:
    """The header names and the delimiter of a delimited bead table."""
    import csv as _csv

    from .format_sniff import file_text_encoding

    with open(path, newline="", encoding=file_text_encoding(path)) as handle:
        sample = handle.read(4096)
    if not sample.strip():
        return [], ","
    try:
        delimiter = _csv.Sniffer().sniff(sample, delimiters=",\t;").delimiter
    except _csv.Error:
        delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
    line = sample.splitlines()[0]
    return [cell.strip() for cell in next(_csv.reader([line], delimiter=delimiter))], delimiter


def _csv_header_names(path: Path) -> list[str]:
    return _csv_header(path)[0]


_FIELD_READERS = {
    ".npy": _npy_field_names,
    ".mat": _mat_struct_names,
    ".json": _json_prefix_names,
    ".csv": _csv_header_names,
    ".tsv": _csv_header_names,
}
#: The reader suffix for a content kind, for a file whose name does not say
#: (opened by its content, see ``core.open_resolution``).
_KIND_SUFFIX = {"npy": ".npy", "mat": ".mat", "hdf5": ".mat", "json": ".json",
                "delimited": ".csv"}


def _reader_suffix(target: Path, content: str | None = None) -> str:
    """The suffix that picks *target*'s reader: its own when it has a readable
    one that its content does not contradict, else the one its content calls
    for (a NumPy bead table named ``.mat`` is read as NumPy, as the router
    opens it). *content*: the content kind the caller already opened the file
    by (a rescue after the name's reader failed); it decides, so a JSON bead
    table named ``.mat`` is not given to the MAT reader a second time."""
    suffix = target.suffix.lower()
    if content is not None:
        return _KIND_SUFFIX.get(content, suffix)
    if not target.is_file():
        return suffix
    from .open_resolution import contradicting_kind

    content = contradicting_kind(target)
    if content is None and suffix in _FIELD_READERS:
        return suffix
    if content is None:
        from .format_sniff import sniff_format

        content = sniff_format(target)
    return _KIND_SUFFIX.get(content or "", suffix)


def is_mbm_points_file(path) -> bool:
    """Whether *path* is a standalone MBM bead table.

    Every check reads only a header / prefix, because the router probes this
    predicate for every ``.mat``, ``.npy``, ``.json`` and ``.csv`` it opens.
    A ``.json`` may be given as its :class:`~minflux_viewer.core.json_probe.JsonProbe`,
    and a file resolved by its content as a
    :class:`~minflux_viewer.core.formats.ContentTarget` (read as that
    extension -- a CSV bead table named ``.mat``). An unreadable file is
    simply "not one".
    """
    from .formats import ContentTarget
    from .json_probe import JsonProbe

    if isinstance(path, JsonProbe):
        return is_mbm_points_fields(_json_prefix_names(path))
    if isinstance(path, ContentTarget):
        return is_mbm_points_fields(_field_names(Path(path.path), path.extension))
    target = Path(path)
    own = target.suffix.lower()
    names = _field_names(target, own)
    if names:
        return is_mbm_points_fields(names)
    # Nothing read by the name's own reader: the content may say otherwise (a
    # NumPy table named .mat, or no readable suffix). Asked only now, so an
    # ordinary file costs no second read (the prefix budget of the router).
    by_content = _reader_suffix(target)
    if by_content == own:
        return False
    return is_mbm_points_fields(_field_names(target, by_content))


def _field_names(target: Path, suffix: str) -> list[str]:
    """Field names by the reader for *suffix*; ``[]`` when it has none or fails."""
    reader = _FIELD_READERS.get(suffix)
    if reader is None:
        return []
    try:
        return list(reader(target))
    except (OSError, TypeError, ValueError, EOFError, NotImplementedError):
        return []


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------

def _points_from_columns(columns: dict) -> np.ndarray:
    """Flat columns -> the model ``points`` array, recomposing ``xyz``."""
    lowered = {str(key).strip().lower(): value for key, value in columns.items()}
    vector = lowered.get(_XYZ_VECTOR)
    if vector is not None:
        xyz = np.asarray(vector, dtype=float).reshape(-1, 3)
    else:
        missing = [name for name in _XYZ_COMPONENTS if name not in lowered]
        if missing:
            raise ValueError(
                "MBM bead table is missing the position column(s) "
                f"{', '.join(missing)}."
            )
        xyz = np.column_stack([
            np.asarray(lowered[name], dtype=float).ravel()
            for name in _XYZ_COMPONENTS
        ])
    n = int(xyz.shape[0])
    points = np.zeros(n, dtype=POINTS_DTYPE)
    points["xyz"] = xyz
    points["gri"] = np.asarray(lowered["gri"]).ravel()[:n].astype(np.int64)
    points["tim"] = np.asarray(lowered["tim"], dtype=float).ravel()[:n]
    if "str" in lowered:
        points["str"] = np.asarray(lowered["str"], dtype=float).ravel()[:n]
    return points


def read_mbm_points(path, *, content: str | None = None) -> np.ndarray:
    """Read a standalone MBM companion into the model ``points`` array.

    Raises ``ValueError`` when *path* is not a bead table, so a caller never has
    to guess whether an empty result means "no beads" or "wrong file".
    *content*: the content kind the file is being opened by, when that is not
    what its name says (``core.open_resolution``).
    """
    target = Path(path)
    suffix = _reader_suffix(target, content)

    if suffix == ".npy":
        array = np.load(str(target), allow_pickle=False)
        names = list(getattr(array.dtype, "names", None) or ())
        columns = {name: array[name] for name in names}
    elif suffix == ".mat":
        from scipy.io import loadmat

        value = loadmat(str(target), variable_names=["mbm"]).get("mbm")
        if value is None:
            raise ValueError(f"'{target.name}' has no 'mbm' bead struct.")
        # savemat wrote one struct with length-N array fields, so it comes back
        # as a 1x1 structured array whose scalar fields are (1, N) row vectors
        # while the position field keeps its (N, 3) shape.
        value = np.asarray(value)
        record = value.reshape(-1)[0]
        columns = {}
        for name in (getattr(value.dtype, "names", None) or ()):
            field = np.asarray(record[name])
            columns[name] = (field if field.ndim == 2 and field.shape[1] == 3
                             else field.ravel())
    elif suffix == ".json":
        records = json.loads(target.read_text(encoding="utf-8-sig"))
        if not isinstance(records, list) or not records:
            raise ValueError(f"'{target.name}' is not a JSON array of bead records.")
        columns = {key: np.array([record.get(key) for record in records])
                   for key in records[0]}
    elif suffix in {".csv", ".tsv"}:
        from .format_sniff import file_text_encoding

        # The delimiter the header was read with: a table opened by its
        # content has no suffix to say it.
        names, delimiter = _csv_header(target)
        values = np.loadtxt(str(target), delimiter=delimiter, skiprows=1, ndmin=2,
                            encoding=file_text_encoding(target))
        columns = {name: values[:, index] for index, name in enumerate(names)}
    else:
        raise ValueError(f"'{target.name}' is not a readable MBM companion format.")

    if not is_mbm_points_fields(columns.keys()):
        found = ", ".join(str(key) for key in columns) or "none"
        raise ValueError(
            f"'{target.name}' is not an MBM bead table (found columns: {found})."
        )
    return _points_from_columns(columns)


def _export_metadata_document(path: Path, kind: str) -> dict | None:
    """Only explicitly marked acquisition metadata can annotate a bead table."""
    from .msr_export_metadata import MARKER, SCHEMA

    if not path.exists():
        return None
    with path.open(encoding="utf-8-sig") as stream:
        document = json.load(stream)
    if not isinstance(document, dict) or MARKER not in document:
        return None
    marker = document[MARKER]
    if not isinstance(marker, dict):
        raise ValueError(f"Invalid MSR export marker in {path.name}")
    if marker.get("kind") != kind:
        return None
    if marker.get("schema") != SCHEMA:
        raise ValueError(f"Unsupported MSR export metadata schema in {path.name}")
    if not isinstance(document.get("content"), dict):
        raise ValueError(f"Invalid MSR export metadata content in {path.name}")
    return document


def read_mbm_companion(path, *, content: str | None = None) -> tuple[np.ndarray, dict]:
    """Read points with their sibling bead names, used set and recorded ROIs.

    Bare tables remain supported. Annotation uses marked siblings in the same
    folder; it never reopens the original MSR or a large localization table.
    """
    from .acquisition_metadata import rois_from_attrs, unique_rois

    target = Path(path)
    points = read_mbm_points(target, content=content)
    document = _export_metadata_document(target.with_name(target.stem + "_metadata.json"), "mbm_metadata")
    if document is None:
        return points, {}
    metadata = dict(document["content"])
    pbg, used = metadata.get("points_by_gri", {}), metadata.get("used", [])
    pbg = {} if pbg is None else pbg
    used = [] if used is None else used
    if not isinstance(pbg, dict) or not all(isinstance(value, dict) for value in pbg.values()):
        raise ValueError("Invalid bead-name mapping in MBM metadata")
    if not isinstance(used, list) or not all(isinstance(value, str) for value in used):
        raise ValueError("Invalid used-bead list in MBM metadata")
    if pbg:
        known = {int(value.get("gri", key)) for key, value in pbg.items()}
        missing = {int(value) for value in points["gri"]} - known
        if missing:
            raise ValueError(f"MBM metadata does not describe the table's bead IDs: {sorted(missing)}")
    metadata["acquisition_rois"] = []
    if target.stem.lower().endswith("_mbm"):
        attrs = _export_metadata_document(target.with_name(target.stem[:-4] + "_metadata.json"), "source_metadata")
        if attrs is not None:
            for identity in ("source", "dataset_key", "did"):
                if document.get(identity) is not None and attrs.get(identity) is not None and document[identity] != attrs[identity]:
                    raise ValueError(f"MBM and source metadata disagree on {identity}")
            did = document.get("did") or attrs.get("did")
            metadata["acquisition_rois"] = [roi for roi in unique_rois(rois_from_attrs(attrs["content"].get("", {})))
                                             if did and roi.did == did]
    return points, metadata
