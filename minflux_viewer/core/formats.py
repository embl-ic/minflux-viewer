"""The single registry of file formats this application reads and writes.

Every format table used to be written out by hand in several places -- the save
writers, the save dialog, the Preferences checkboxes, the MSR reader's export
checkboxes, and the drag-and-drop router -- so adding or retiring one format
meant editing six files and hoping none was missed. This module is the one
source of truth; the others derive from it.

Two things are declared per format:

* **How it is written** -- extension, label, whether it can hold only canonical
  raw data, and whether it is offered by default.
* **What opening it should DO** -- which is not always "load a dataset". A
  ``.msr`` opens the MSR reader, a filter preset opens the Filter dialog, a ROI
  set goes to the ROI Manager, a metadata sidecar is applied as a recipe to an
  existing dataset, a ``.py`` script opens in the Script Editor without being
  run. :class:`OpenAction` names those routes so the router can
  dispatch without a chain of special cases.

**Ambiguous extensions are resolved by content, in a declared order.** ``.json``
is the reason: it may be a ROI set, a filter preset, a metadata sidecar or
actual localization data. Each of the first three carries a positive marker, so
they are probed first and *data is the fallback*. The router previously tried to
load data first and only looked for a filter preset if that raised, which made a
malformed data file indistinguishable from a filter file.

Qt-free and pure, so the routing table is testable without a GUI.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

__all__ = [
    "OpenAction",
    "FormatSpec",
    "FORMATS",
    "normalize_path",
    "save_formats",
    "offered_save_formats",
    "default_save_formats",
    "raw_only_formats",
    "extension_for",
    "label_for",
    "spec_for",
    "supported_extensions",
    "folder_scan_extensions",
    "action_extensions",
    "roi_extensions",
    "drop_on_dataset_extensions",
    "resolve_open",
    "ContentTarget",
    "writer_for",
]


class OpenAction(str, Enum):
    """What opening a file should do -- not always "load a dataset"."""

    DATASET = "dataset"                  # normal localization dataset load
    MSR_READER = "msr_reader"            # the MSR reader dialog (parse + choose)
    IMAGE_VIEWER = "image_viewer"        # standalone TIFF/OBF image viewer
    SPREADSHEET_DIALOG = "spreadsheet"   # column-mapping confirmation dialog
    ROI_MANAGER = "roi_manager"          # ROI set -> ROI Manager
    FILTER_DIALOG = "filter_dialog"      # filter preset -> Filter dialog rows
    METADATA_RECIPE = "metadata_recipe"  # sidecar -> applied to a dataset
    MBM_INFO = "mbm_info"                # standalone bead table -> MBM info window
    SCRIPT_EDITOR = "script_editor"      # Python script -> Script Editor, never run
    SEQUENCE_VIEWER = "sequence_viewer"  # MINFLUX acquisition sequence -> read-only viewer
    METADATA_VIEWER = "metadata_viewer"  # marked MSR conversion metadata/manifest
    UNDETERMINED = "undetermined"        # .json the fast probe could not decide -> classify off the UI thread


@dataclass(frozen=True)
class FormatSpec:
    key: str
    label: str
    extensions: tuple[str, ...] = ()
    action: OpenAction = OpenAction.DATASET

    # --- write side -------------------------------------------------------
    #: A writer exists: ``core.save.save_processed`` accepts this key.
    writable: bool = False
    #: Listed in the Save UI (File > Save As, the Save/Export dropdown, the
    #: Preferences checkboxes). Separate from ``writable`` so a writer can be
    #: kept and reachable from scripting while its menu entry is withdrawn.
    offered: bool = True
    #: Can carry only canonical raw data, never a baked snapshot.
    raw_only: bool = False
    #: Ticked in a fresh installation's Preferences.
    default_offered: bool = False

    # --- read side --------------------------------------------------------
    readable: bool = True
    #: ``core.format_sniff`` key this format is reached by, when it has one.
    sniff_key: str | None = None
    #: Dotted ``module:function`` content predicate for an ambiguous extension.
    detect: str | None = None
    #: Hover help in Preferences > Data: what the format is for, in a sentence
    #: or two. Here rather than in the dialog so the name and its explanation
    #: cannot drift apart. Kept short deliberately -- it is a tooltip, and
    #: naming the *kind* of thing stored beats listing every instance of it.
    blurb: str = ""
    #: Lower is probed first when several formats share an extension.
    detect_order: int = 100
    #: May be dropped **onto a dataset row** to act on that dataset.
    drop_on_dataset: bool = False
    #: Picked up when a FOLDER is dropped. A folder drop means "open the data
    #: in it"; a format that is not data is opened only when named itself.
    folder_scan: bool = True
    notes: str = ""
    #: Lazy writer registered by a backend; resolved only when selected.
    writer: str | None = None


FORMATS: tuple[FormatSpec, ...] = (
    # --- this application's own format ------------------------------------
    FormatSpec(
        # The menus say "Viewer format": which storage library is underneath is
        # not something a user has to care about. Preferences is the one place
        # that spells out Zarr v2, for anyone who does.
        "zarr", "Viewer format (.zarr)", (".zarr",), OpenAction.DATASET,
        writable=True, raw_only=True, default_offered=True, sniff_key="zarr",
        notes="Self-contained: raw canonical data plus processing state, no sidecar.",
        blurb="The application's own format, and the recommended default. "
              "Data and processing metadata are stored in the same file, with "
              "nothing to keep alongside it. An overlay saves every channel.",
    ),
    FormatSpec(
        "zarr_zip", "MINFLUX Viewer Zarr v2, single file (.zarr.zip)",
        (".zarr.zip",), OpenAction.DATASET,
        # Withdrawn from the Save UI (2026-09-08) while the writer, the reader
        # and every test are kept: one Zarr form in the menus is enough, and the
        # directory store is the one that takes a processing-only update.
        writable=True, offered=False, raw_only=True, default_offered=True,
        sniff_key="zarr",
        notes="The same store sealed into one file: raw data plus processing "
              "state, opens without unpacking. It cannot take a "
              "processing-only update -- a zip appends rather than replaces a "
              "member -- so saving over one always rewrites it. Use the .zarr "
              "directory when you want in-place processing updates.",
    ),
    # --- MINFLUX defaults --------------------------------------------------
    # Declaration order IS menu order: save_formats() and offered_save_formats()
    # preserve it, so the Save As menu, the Save/Export dropdown and the
    # Preferences checkboxes cannot disagree about how the formats are listed.
    FormatSpec(
        "npy", "NumPy (.npy)", (".npy",), OpenAction.DATASET,
        writable=True, default_offered=True, sniff_key="npy",
        blurb="One dataset per file, for analysis elsewhere. Compact and quick. "
              "Processing metadata goes in a JSON file beside the data, so keep "
              "the pair together.",
    ),
    FormatSpec(
        "mat", "MATLAB (.mat)", (".mat",), OpenAction.DATASET,
        writable=True, default_offered=True, sniff_key="mat",
        blurb="One dataset per file, for analysis elsewhere. Compact and quick. "
              "Processing metadata goes in a JSON file beside the data, so keep "
              "the pair together.",
    ),
    FormatSpec(
        "json", "JSON (.json)", (".json",), OpenAction.DATASET,
        writable=True, default_offered=True, sniff_key="json",
        blurb="Text, for tools that read nothing else. Many times larger and "
              "slower than .mat or .npy — a large acquisition can take minutes "
              "and gigabytes.",
        # Probed last: the other .json kinds carry positive markers, plain
        # localization data does not.
        detect_order=900,
    ),
    # --- generic table interchange ----------------------------------------
    FormatSpec(
        "csv", "Canonical table (.csv)", (".csv",), OpenAction.SPREADSHEET_DIALOG,
        writable=True, default_offered=True, sniff_key="spreadsheet",
        blurb="Text: every field of every iteration, in the source's column "
              "order. Reopens directly as MINFLUX data; another program's table "
              "goes through column mapping. Far larger and slower than .mat or .npy.",
        notes="The interchange path for arbitrary localization tables "
              "(ThunderSTORM/SMAP/Picasso column conventions) shares the .csv "
              "extension. A table this application wrote is recognised by its "
              "header alone (spreadsheet_loader.minflux_table_kind: itr, vld and "
              "loc_x/loc_y -- or xnm/ynm for a processed table) and loaded by "
              "load_csv without the mapping dialog; any other opens the dialog. "
              "This label is the ALL-ITERATION canonical writer, which is what "
              "the MSR reader exports and what the Save/Export dialog reaches "
              "under More options; the viewer's menus offer the custom column "
              "picker under the same .csv extension.",
    ),
    FormatSpec(
        # ``.obf`` is the same OBF container Imspector also writes under that
        # name; both extensions are read-only acquisition inputs. The only
        # writer is the script-only api.msr_export.save_msr_experimental, which
        # deliberately does not register here: no save route may reach it.
        "msr", "Imspector file (.msr)", (".msr", ".obf"), OpenAction.MSR_READER,
        writable=False, offered=False, raw_only=True, sniff_key="msr",
        notes="Opening goes through the MSR reader, unless the file carries our "
              "own processing state (from an older version or the experimental "
              "script-only writer), which opens directly.",
        blurb="MSR export is disabled in the viewer to preserve .msr files as "
              "original raw acquisition records. Save processing, including the "
              "Z scaling factor, in MINFLUX Viewer Zarr (.zarr), or export to "
              "another format. Scripts can call the experimental "
              "mfv.io.save_msr_experimental().",
    ),
    FormatSpec(
        "spreadsheet", "Spreadsheet table",
        (".tsv", ".txt", ".xlsx", ".xlsm"), OpenAction.SPREADSHEET_DIALOG,
        sniff_key="spreadsheet",
    ),
    # --- read-only ---------------------------------------------------------
    FormatSpec(
        "npz", "NumPy zip (.npz)", (".npz",), OpenAction.DATASET,
        writable=False, sniff_key="npz",
        notes="Retired as a save format; the reader stays so existing files open.",
    ),
    # --- pixel images: shown in the image viewer, never datasets --------------
    # Viewing only. Anything more (processing, measuring, other vendor formats)
    # belongs in Fiji or napari. A folder drop opens data, so images in a
    # dropped folder are listed in the Log, not opened one window each.
    FormatSpec(
        "tiff", "TIFF image", (".tif", ".tiff"), OpenAction.IMAGE_VIEWER,
        sniff_key="tiff", drop_on_dataset=True, folder_scan=False,
        notes="Images are not datasets. Dropped on a dataset row it becomes a "
              "confocal channel instead.",
    ),
    FormatSpec(
        "raster_image", "PNG / JPEG / BMP / GIF / WebP image",
        (".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp"), OpenAction.IMAGE_VIEWER,
        folder_scan=False,
        notes="Read by Qt's image reader (core.raster_image_source): one plane, "
              "grey or colour, 8 or 16 bit. No pixel size is taken from these "
              "files -- their resolution tags describe printing, not the sample.",
    ),
    FormatSpec(
        "hdf5_image", "HDF5 image (.h5 / .hdf5 / Imaris .ims)",
        (".h5", ".hdf5", ".ims"), OpenAction.IMAGE_VIEWER,
        folder_scan=False,
        notes="core.hdf5_image_source: an Imaris file shows its full-resolution "
              "image with its channels and voxel size; any other HDF5 file lists "
              "its numeric arrays of two or more dimensions as series.",
    ),
    FormatSpec(
        "vector_image", "SVG / PDF drawing (preview)",
        (".svg", ".svgz", ".pdf"), OpenAction.IMAGE_VIEWER,
        folder_scan=False,
        notes="core.vector_image_source: Qt's SVG and PDF readers draw a pixel "
              "preview on white; each PDF page is a series, drawn when shown. A "
              "preview only -- zooming enlarges its pixels.",
    ),
    FormatSpec(
        "msr_export_metadata", "MSR conversion metadata", (".json",),
        OpenAction.METADATA_VIEWER, detect_order=9, folder_scan=False,
        detect="minflux_viewer.core.msr_export_metadata:is_msr_export_metadata",
        notes="Versioned conversion manifests, MBM and source metadata; never localization input.",
    ),
    # --- things that act on an existing dataset ---------------------------
    FormatSpec(
        "roi_set", "ROI set", (".json", ".roi", ".zip"), OpenAction.ROI_MANAGER,
        detect="minflux_viewer.core.roi:is_roi_json_file",
        detect_order=20, drop_on_dataset=True,
    ),
    FormatSpec(
        "filter_preset", "Filter preset", (".json",), OpenAction.FILTER_DIALOG,
        detect="minflux_viewer.core.filter_io:is_filter_json_file",
        detect_order=30, drop_on_dataset=True,
    ),
    FormatSpec(
        "metadata_sidecar", "Processing metadata sidecar", (".json",),
        OpenAction.METADATA_RECIPE,
        detect="minflux_viewer.core.save:is_metadata_json_file",
        # ⚠ FIRST of the .json kinds. It is the only one that identifies itself
        # by a dedicated top-level marker; the ROI-set and filter-preset tests
        # are shape/key-intersection guesses, and a sidecar legitimately carries
        # both a "rois" list and filter specs, so on shape it looks like either.
        # The strongest claim has to be asked first.
        detect_order=10, drop_on_dataset=True,
    ),
    # --- a component, not a dataset ---------------------------------------
    FormatSpec(
        "mbm_points", "MBM bead companion",
        (".mat", ".npy", ".json", ".csv"), OpenAction.MBM_INFO,
        detect="minflux_viewer.core.mbm_file:is_mbm_points_file",
        detect_order=40,
        notes="The '<stem>_mbm' companion the MSR reader writes beside the "
              "localizations, because these formats cannot carry both in one "
              "file. It is bead reference data, not localizations, so it opens "
              "the MBM info window rather than loading as an (empty) dataset.",
    ),
    # --- an acquisition description, not data ------------------------------
    FormatSpec(
        "sequence", "MINFLUX acquisition sequence", (".json",), OpenAction.SEQUENCE_VIEWER,
        detect="minflux_viewer.core.acquisition_sequence:is_sequence_json_file",
        # After the annotation kinds, whose markers win a conflict; before data.
        detect_order=50, folder_scan=False,
        notes="The JSON that defines a MINFLUX measurement (iterations, patterns, "
              "thresholds), as kept in Imspector's sequence folder. Opens a "
              "read-only viewer; never attached to a dataset. Skipped when a "
              "folder is dropped: it describes an acquisition, it is not data.",
    ),
    # --- not data at all ---------------------------------------------------
    FormatSpec(
        "python_script", "Python script (.py)", (".py",), OpenAction.SCRIPT_EDITOR,
        folder_scan=False,
        notes="Opens in the Script Editor to read or edit. Opening never runs "
              "it, so a script that would fail, or is not finished, opens the "
              "same way. Skipped when a folder is dropped: that means 'open the "
              "data in it', and a data folder often holds analysis scripts.",
    ),
)

_BY_KEY = {spec.key: spec for spec in FORMATS}

#: What :func:`resolve_open` answers for a ``.json`` whose bounded fast-path
#: read cannot decide its kind (whitespace padding, a first record longer than
#: the budget, an object whose deciding keys may still follow). Not a format:
#: the caller finishes the classification with ``resolve_open(path, deep=True)``
#: -- off the UI thread -- rather than guessing "data".
UNDETERMINED = FormatSpec(
    "undetermined_json", "JSON (not yet classified)", (".json",), OpenAction.UNDETERMINED,
    readable=False,
)


@dataclass(frozen=True)
class ContentTarget:
    """A file handed to a content predicate as if it had *extension*.

    What :func:`resolve_open` gives a shared extension's predicates when it
    resolves a file by its content (``extension=``): a CSV bead table named
    ``.mat`` must be read by the CSV reader there, not by its name's. A
    predicate that does not take one answers "not this kind" (``TypeError``).
    The ``.json`` predicates get the probe of the file instead.
    """

    path: Path
    extension: str


def normalize_path(key: str, path) -> Path:
    """Give *path* the extension of format *key*.

    ``Path.with_suffix`` only replaces the LAST suffix, so it turns
    ``run.zarr`` into ``run.zarr.zip`` correctly but also turns an already
    correct ``run.zarr.zip`` into ``run.zarr.zarr.zip``. Compound extensions
    therefore need explicit handling.
    """
    target = Path(path)
    ext = _BY_KEY[key].extensions[0]
    name = target.name
    lower = name.lower()
    if lower.endswith(ext):
        return target
    # Strip any extension this application owns, then append the wanted one.
    for known in sorted(
            {e for spec in FORMATS for e in spec.extensions},
            key=len, reverse=True):
        if lower.endswith(known):
            name = name[: -len(known)]
            break
    else:
        name = target.stem if target.suffix else name
    return target.with_name(name + ext)


def save_formats() -> tuple[FormatSpec, ...]:
    """Every format a writer exists for, in declaration order.

    Includes formats withdrawn from the menus (``offered=False``), because
    ``core.save`` must still accept them from scripting and the MSR reader.
    """
    return tuple(spec for spec in FORMATS if spec.writable)


def offered_save_formats() -> tuple[FormatSpec, ...]:
    """The formats the Save UI lists, in menu order."""
    return tuple(spec for spec in FORMATS if spec.writable and spec.offered)


def default_save_formats() -> list[str]:
    """Format keys ticked in a fresh installation."""
    return [spec.key for spec in FORMATS
            if spec.writable and spec.offered and spec.default_offered]


def raw_only_formats() -> set[str]:
    return {spec.key for spec in FORMATS if spec.raw_only}


def extension_for(key: str) -> str:
    return _BY_KEY[key].extensions[0]


def label_for(key: str) -> str:
    return _BY_KEY[key].label


def spec_for(key: str) -> FormatSpec:
    """The whole spec, for a caller that needs more than one field of it."""
    return _BY_KEY[key]


def supported_extensions() -> tuple[str, ...]:
    """Every extension the application will attempt to open."""
    seen: list[str] = []
    for spec in FORMATS:
        if not spec.readable:
            continue
        for ext in spec.extensions:
            if ext not in seen:
                seen.append(ext)
    return tuple(seen)


def folder_scan_extensions() -> tuple[str, ...]:
    """The extensions a dropped folder is scanned for: its data, not scripts."""
    seen: list[str] = []
    for spec in FORMATS:
        if not (spec.readable and spec.folder_scan):
            continue
        for ext in spec.extensions:
            if ext not in seen:
                seen.append(ext)
    return tuple(seen)


def action_extensions(action: OpenAction) -> tuple[str, ...]:
    """Extensions that are opened by *action* whatever their content.

    Only an extension no other format shares qualifies, so the answer never
    depends on probing a file.
    """
    owned = [ext for spec in FORMATS if spec.readable and spec.action is action
             for ext in spec.extensions]
    shared = {ext for spec in FORMATS if spec.readable and spec.action is not action
              for ext in spec.extensions}
    return tuple(dict.fromkeys(ext for ext in owned if ext not in shared))


def roi_extensions() -> frozenset[str]:
    """Extensions that always mean a ROI set, whatever their content."""
    roi = _BY_KEY["roi_set"]
    shared = {e for spec in FORMATS if spec is not roi for e in spec.extensions}
    return frozenset(set(roi.extensions) - shared)


def drop_on_dataset_extensions() -> tuple[str, ...]:
    seen: list[str] = []
    for spec in FORMATS:
        if spec.drop_on_dataset:
            for ext in spec.extensions:
                if ext not in seen:
                    seen.append(ext)
    return tuple(seen)


def _load_predicate(dotted: str):
    module_name, _, attr = dotted.partition(":")
    from importlib import import_module

    return getattr(import_module(module_name), attr)


def resolve_open(path, *, deep: bool = False,
                 extension: str | None = None) -> FormatSpec | None:
    """The format a path should be opened as, or ``None`` if unsupported.

    Candidates sharing the extension are probed in ``detect_order``; a spec with
    no ``detect`` matches unconditionally, which is why plain data sits last.
    Expected I/O, type, value or EOF detection errors mean "not this kind".
    Unexpected failures propagate rather than silently select another reader.

    A ``.json`` is classified from one bounded read (the fast path). When that
    cannot decide, the answer is :data:`UNDETERMINED` -- never a guess -- and
    ``deep=True`` reads further until it can (``json_probe.deep_probe_json``),
    which the application does off the UI thread.

    *extension* resolves the file as if it had that extension: what
    ``core.open_resolution`` asks once the content has shown what a file really
    is, so a misnamed ``.json`` kind still goes through the ``.json`` rules --
    and any other shared extension's predicates read it as that extension
    (:class:`ContentTarget`), not by its name.
    """
    p = Path(path)
    # Compound suffixes matter: ".zarr.zip" is a sealed store, NOT the ".zip"
    # RoiSet it would otherwise resolve to. Longest match wins.
    suffixes = [s.lower() for s in p.suffixes]
    tails = ["".join(suffixes[-n:]) for n in range(len(suffixes), 0, -1)]
    if extension is not None:
        tails = [extension.lower()]
    candidates: list[FormatSpec] = []
    for ext in tails:
        candidates = sorted(
            (spec for spec in FORMATS if spec.readable and ext in spec.extensions),
            key=lambda spec: spec.detect_order,
        )
        if candidates:
            break
    if not candidates:
        return None
    # Content detection exists only to split a SHARED extension. When one format
    # owns the extension outright the answer is already known, and probing would
    # wrongly reject it -- a ``.roi`` is a ROI set whatever its bytes say, and
    # ``is_roi_json_file`` would refuse it for not being JSON.
    if len(candidates) == 1:
        return candidates[0]
    # ``.json`` kinds are all decided from ONE bounded read of the file, shared
    # by every predicate (they accept the probe as well as a path): a
    # multi-gigabyte localization array was decoded twice just to be told
    # apart from a sidecar and a filter preset.
    # A Path; the probe of a .json; or, resolved by content, the file as that
    # extension -- its name's reader has nothing to say then.
    target: object = p if extension is None else ContentTarget(p, tails[0])
    if tails[0] == ".json" or (extension is None and p.suffix.lower() == ".json"):
        from .json_probe import deep_probe_json, probe_json

        try:
            probe = deep_probe_json(p) if deep else probe_json(p)
        except OSError:
            probe = None
        if probe is not None and not probe.conclusive:
            return UNDETERMINED
        target = probe if probe is not None else p
    for spec in candidates:
        if spec.detect is None:
            return spec
        try:
            if _load_predicate(spec.detect)(target):
                return spec
        except (OSError, TypeError, ValueError, EOFError):
            continue
    return None


def writer_for(key: str):
    """Resolve a format backend through its declared writer capability."""
    dotted = spec_for(key).writer
    if dotted is None:
        raise ValueError(f"Format {key!r} has no registered backend writer")
    return _load_predicate(dotted)
