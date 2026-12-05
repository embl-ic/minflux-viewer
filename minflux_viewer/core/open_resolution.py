"""How to open one file the user named: its extension first, its content second.

The format registry (:mod:`core.formats`) says what a file *claims* to be from
its extension; :mod:`core.format_sniff` says what its bytes are. This module
puts the two together, in this order:

1. **A known extension is trusted.** The file is opened as that format; a
   shared extension still goes through the registry's content predicates.
2. **Unless a signature contradicts it** (the pre-flight check). A file whose
   bytes carry another format's signature cannot open as what its name says --
   a NumPy array named ``.json``, an OBF file named ``.npy`` -- so that doomed
   attempt is skipped and the file opens as what it is. Only a binary signature
   counts; text structure never overrides an extension.
3. **A failed open is checked once** (:func:`rescue_after_failure`). If the
   content is a different known kind, the file is opened again as that kind,
   once -- and its readers are told that kind (``OpenDecision.content``), so a
   reader that picks its parser by suffix does not repeat the failed one. If it
   is the same kind, or nothing known, the original error stands: a corrupt
   ``.npy`` is reported as a corrupt ``.npy``, not as something else.
4. **An unknown or missing extension goes straight to the content.**

Every decision is written to the ``minflux_viewer.file_open`` logger, which the
application shows in its Console window, so a file opened by its content -- or
one that could not be opened -- is never silent. What the user must know (a
file opened as something its name does not say) the caller also puts in the Log.

Qt-free and pure.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from . import formats
from .format_sniff import KIND_LABELS, SIGNATURE_KINDS, TEXT_KINDS, sniff_format

__all__ = [
    "LOGGER_NAME", "Outcome", "OpenDecision", "plan_open", "rescue_after_failure", "by_extension",
    "spec_for_content", "allowed_kinds", "contradicting_kind", "extension_of", "directory_kind",
    "is_viewer_zarr_store", "report", "supported_extensions_text",
]

LOGGER_NAME = "minflux_viewer.file_open"
_LOG = logging.getLogger(LOGGER_NAME)


class Outcome(str, Enum):
    """What a decision is, as the Console names it."""

    OPEN = "OPEN"                       # by its extension
    RESCUED = "RESCUED"                 # its content is another known kind
    BY_CONTENT = "BY-CONTENT"           # no usable extension; identified by content
    UNDETERMINED = "UNDETERMINED"       # a .json classified in the background
    NOT_SUPPORTED = "NOT-SUPPORTED"     # recognised, but not something this app opens
    UNSUPPORTED = "UNSUPPORTED"         # neither the extension nor the content is known


#: Signature kinds each extension's format may legitimately carry. A signature
#: outside this set contradicts the extension (rule 2). Text extensions allow
#: none, because no binary signature is text.
_EXTENSION_SIGNATURES: dict[str, frozenset[str]] = {
    ".npy": frozenset({"npy"}),
    # A zip whose members are not all arrays (an NPZ with a README added) is
    # still read by NumPy: an unclassified zip is uncertain, not a contradiction.
    # The same holds for every zip-based extension below.
    ".npz": frozenset({"npz", "zip"}),
    # MATLAB v4 has no signature; v7.3 is HDF5 behind a MATLAB header, and the
    # MAT reader is the one that tries a bare HDF5 file named .mat.
    ".mat": frozenset({"mat", "hdf5"}),
    ".zarr.zip": frozenset({"zarr_zip", "zip"}),
    ".zip": frozenset({"roi_zip", "zip"}),
    ".roi": frozenset({"roi"}),
    ".xlsx": frozenset({"xlsx", "zip"}),
    ".xlsm": frozenset({"xlsx", "zip"}),
    ".msr": frozenset({"obf"}),
    ".obf": frozenset({"obf"}),
    ".tif": frozenset({"tiff"}),
    ".tiff": frozenset({"tiff"}),
    ".png": frozenset({"png"}),
    ".jpg": frozenset({"jpeg"}),
    ".jpeg": frozenset({"jpeg"}),
    ".gif": frozenset({"gif"}),
    ".bmp": frozenset({"bmp"}),
    ".webp": frozenset({"webp"}),
    ".h5": frozenset({"hdf5", "mat"}),
    ".hdf5": frozenset({"hdf5", "mat"}),
    ".ims": frozenset({"hdf5"}),
    ".pdf": frozenset({"pdf"}),
}
#: The text kind each text extension carries (the same kind is no rescue).
_EXTENSION_TEXT: dict[str, str] = {
    ".json": "json", ".csv": "delimited", ".tsv": "delimited", ".txt": "delimited",
    ".svg": "svg",
}
#: Text extensions whose content may look like any text kind: a script's first
#: line can hold commas or open a list, and that does not make it a table or
#: JSON -- so a script that fails to read is never "rescued" as one.
_ANY_TEXT_EXTENSIONS = frozenset({".py"})

#: The extension a content kind is opened under, so a misnamed file goes
#: through the same registry rules (shared-extension predicates included) as a
#: correctly named one.
_CONTENT_EXTENSION: dict[str, str] = {
    "npy": ".npy", "npz": ".npz", "mat": ".mat", "hdf5": ".h5", "xlsx": ".xlsx",
    "zarr_zip": ".zarr.zip", "roi_zip": ".zip", "roi": ".roi", "tiff": ".tif",
    "obf": ".msr", "png": ".png", "jpeg": ".jpg", "gif": ".gif", "bmp": ".bmp",
    "webp": ".webp", "pdf": ".pdf", "svg": ".svg", "json": ".json", "delimited": ".csv",
}
#: Kinds recognised only to say what they are.
_NOT_SUPPORTED_KINDS = frozenset({"appledouble", "zip"})
#: Formats whose readers take a directory. Any other format's extension on a
#: folder (``store.json/``, ``data.csv/``) says nothing about it.
_DIRECTORY_FORMATS = frozenset({"zarr"})
#: Formats whose route reads several content kinds, each with its own reader,
#: chosen by the content kind the route is given (``OpenDecision.content``): a
#: ROI set is native JSON, an ImageJ ``.roi`` or a RoiSet zip; a bead table is
#: MAT, NumPy, JSON or CSV. Failing under its name's reader, such a file opened
#: again as the same format with its content's reader is a different attempt,
#: not a repeat (rule 3).
_MULTI_READER_FORMATS = frozenset({"roi_set", "mbm_points"})


@dataclass(frozen=True)
class OpenDecision:
    """How one path is to be opened, and why."""

    path: Path
    outcome: Outcome
    #: What to open it as; ``formats.UNDETERMINED`` for a .json still to be
    #: classified; ``None`` when nothing is opened.
    spec: formats.FormatSpec | None
    #: The (compound) extension seen, lower case; ``""`` when there is none.
    extension: str = ""
    #: What the extension alone said (``None``: not a known extension).
    claimed: formats.FormatSpec | None = None
    #: The content kind, when the content was consulted and identified.
    content: str | None = None
    #: One sentence for the Log and the Console.
    reason: str = ""
    #: Key of the format whose open failed, when this is a rescue after failure.
    rescue_of: str | None = None

    @property
    def content_based(self) -> bool:
        """Opened by what the content is, not by the name -- so a failure of
        this open is final (at most one rescue)."""
        return self.outcome in (Outcome.RESCUED, Outcome.BY_CONTENT)

    @property
    def opens(self) -> bool:
        return self.spec is not None

    def console_line(self) -> str:
        what = self.spec.label if isinstance(self.spec, formats.FormatSpec) else "-"
        if self.spec is formats.UNDETERMINED:
            what = "JSON, classified in the background"
        tail = f" -- {self.reason}" if self.reason else ""
        return f"{self.outcome.value:<13} {self.path.name}  as {what}{tail}"


def by_extension(path, spec) -> OpenDecision:
    """A plain by-extension decision, for a route reached without ``plan_open``."""
    return OpenDecision(Path(path), Outcome.OPEN, spec, extension_of(path), spec, None,
                        "by its extension")


def report(outcome: str, name, detail: str = "") -> None:
    """Write one file-opening record to the Console (the logger)."""
    label = outcome.value if isinstance(outcome, Outcome) else str(outcome)
    text = f"{label:<13} {Path(str(name)).name}"
    if detail:
        text += f"  {detail}"
    _LOG.info("[open] %s", text)


def _record(decision: OpenDecision) -> OpenDecision:
    _LOG.info("[open] %s", decision.console_line())
    return decision


def supported_extensions_text() -> str:
    """Every extension the application opens, for an "unsupported" message."""
    return ", ".join(formats.supported_extensions())


def extension_of(path) -> str:
    """The extension the registry knows the path by (compound ones such as
    ``.zarr.zip`` first), else the last suffix, else ``""``."""
    p = Path(path)
    suffixes = [s.lower() for s in p.suffixes]
    known = set(formats.supported_extensions())
    for count in range(len(suffixes), 0, -1):
        tail = "".join(suffixes[-count:])
        if tail in known:
            return tail
    return suffixes[-1] if suffixes else ""


def allowed_kinds(extension: str) -> frozenset[str]:
    """The content kinds a file with *extension* may carry without contradiction."""
    kinds = set(_EXTENSION_SIGNATURES.get(extension, frozenset()))
    text = _EXTENSION_TEXT.get(extension)
    if text:
        kinds.add(text)
    if extension in _ANY_TEXT_EXTENSIONS:
        kinds |= TEXT_KINDS
    return frozenset(kinds)


def _contradicts(kind: str | None, extension: str) -> bool:
    """Rule 2: *kind* is a binary signature that *extension*'s format cannot carry."""
    return kind in SIGNATURE_KINDS and kind not in allowed_kinds(extension)


def contradicting_kind(path) -> str | None:
    """The content kind that overrides *path*'s extension by rule 2, else ``None``.

    The same test as the pre-flight in :func:`plan_open`, for a reader that
    picks its parser by suffix: once the router has opened a workbook named
    ``.csv`` as a workbook, the table reader must not parse it as CSV again.
    ``None`` when the extension stands, the content has no signature, or the
    path is not a readable file.
    """
    p = Path(path)
    try:
        if not p.is_file():
            return None
    except OSError:
        return None
    kind = sniff_format(p)
    return kind if _contradicts(kind, extension_of(p)) else None


def spec_for_content(path, kind: str, *, deep: bool = False):
    """The registry format for *path* opened as content *kind* (the registry's
    own predicates included), ``formats.UNDETERMINED`` for a .json that needs a
    fuller read, or ``None`` when that kind is not opened."""
    if kind in _NOT_SUPPORTED_KINDS:
        return None
    extension = _CONTENT_EXTENSION.get(kind)
    if extension is None:
        return None
    return formats.resolve_open(path, deep=deep, extension=extension)


def is_viewer_zarr_store(path) -> bool:
    """A directory holding this application's Zarr v2 store, whatever its name:
    a root ``.zgroup`` and the format marker in the root ``.zattrs``."""
    from .minflux_zarr import FORMAT_ATTR

    p = Path(path)
    attrs = p / ".zattrs"
    try:
        if not (p.is_dir() and (p / ".zgroup").is_file() and attrs.is_file()):
            return False
        if attrs.stat().st_size > 16 * 1024 * 1024:
            return False
        payload = json.loads(attrs.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(payload, dict) and FORMAT_ATTR in payload


def directory_kind(path) -> str | None:
    """``"zarr"`` for this application's store, ``"zarr_v3"`` for a Zarr v3 /
    OME-Zarr store (recognised, not opened), ``None`` for an ordinary folder."""
    p = Path(path)
    if is_viewer_zarr_store(p):
        return "zarr"
    try:
        if (p / "zarr.json").is_file():
            return "zarr_v3"
    except OSError:
        return None
    return None


def _not_supported(p: Path, kind: str, extension: str, claimed=None) -> OpenDecision:
    what = KIND_LABELS.get(kind, kind)
    return OpenDecision(p, Outcome.NOT_SUPPORTED, None, extension, claimed, kind,
                        f"the content is {what}; MINFLUX Viewer does not open it")


def plan_open(path, *, deep: bool = False) -> OpenDecision:
    """Decide how to open a path the user named (rules 1, 2 and 4).

    *deep* lets a ``.json`` be read further when its first part cannot decide
    its kind -- which callers do off the UI thread.
    """
    p = Path(path)
    extension = extension_of(p)

    if p.is_dir():
        kind = directory_kind(p)
        named = formats.resolve_open(p)
        if named is not None and named.key not in _DIRECTORY_FORMATS:
            # A folder named like a file (``store.json/``): only a format
            # that reads directories can claim it; its content decides.
            named = None
        if kind == "zarr_v3" and not (p / ".zgroup").is_file():
            # Recognised, not opened -- also when it is named ``.zarr`` (rule 2
            # for a folder): OME-Zarr stores often are, and the reader is v2.
            return _record(OpenDecision(
                p, Outcome.NOT_SUPPORTED, None, extension, named, "zarr_v3",
                "a Zarr v3 / OME-Zarr store; open it with napari"))
        if named is None:
            if kind == "zarr":
                return _record(OpenDecision(
                    p, Outcome.BY_CONTENT, formats.spec_for("zarr"), extension, None,
                    "zarr", "a MINFLUX Viewer Zarr store not named .zarr"))
            return OpenDecision(p, Outcome.UNSUPPORTED, None, extension, None, None,
                                "an ordinary folder")

    claimed = formats.resolve_open(p, deep=deep)
    if claimed is formats.UNDETERMINED:
        return _record(OpenDecision(p, Outcome.UNDETERMINED, formats.UNDETERMINED,
                                    extension, None, "json",
                                    "the first 64 KiB did not decide its kind"))
    if claimed is not None:
        kind = sniff_format(p) if p.is_file() else None
        if kind is not None and _contradicts(kind, extension):
            what = KIND_LABELS.get(kind, kind)
            if kind in _NOT_SUPPORTED_KINDS:
                return _record(_not_supported(p, kind, extension, claimed))
            target = spec_for_content(p, kind, deep=deep)
            if target is not None:
                reason = (f"its extension {extension} says {claimed.label}, "
                          f"but the content is {what}")
                return _record(OpenDecision(p, Outcome.RESCUED, target, extension,
                                            claimed, kind, reason))
        return _record(OpenDecision(p, Outcome.OPEN, claimed, extension, claimed, kind,
                                    f"by its extension {extension}"))

    # Rule 4: no extension, or one the registry does not know.
    kind = sniff_format(p) if p.is_file() else None
    if kind is None:
        why = ("the file does not exist" if not p.exists()
               else "neither its extension nor its content is a known format")
        return _record(OpenDecision(p, Outcome.UNSUPPORTED, None, extension, None, None,
                                    why))
    if kind in _NOT_SUPPORTED_KINDS:
        return _record(_not_supported(p, kind, extension))
    target = spec_for_content(p, kind, deep=deep)
    if target is None:
        return _record(_not_supported(p, kind, extension))
    unnamed = f"extension {extension} is not a known format" if extension else "no extension"
    return _record(OpenDecision(
        p, Outcome.BY_CONTENT, target, extension, None, kind,
        f"{unnamed}; the content is {KIND_LABELS.get(kind, kind)}"))


def rescue_after_failure(path, attempted: formats.FormatSpec | None, *,
                         error: str = "") -> OpenDecision | None:
    """Rule 3: what a file whose open just failed really is.

    Returns a ``RESCUED`` decision to open it as another known kind, a
    ``NOT_SUPPORTED`` decision when its content is something this application
    does not open (the caller adds that to the error), or ``None`` when the
    original error stands: same kind, or nothing known.
    """
    p = Path(path)
    if not p.is_file():
        return None
    kind = sniff_format(p)
    if kind is None:
        return None
    extension = extension_of(p)
    if kind in allowed_kinds(extension):
        return None                       # what its name says: the error is real
    if kind in _NOT_SUPPORTED_KINDS:
        return _record(_not_supported(p, kind, extension, attempted))
    target = spec_for_content(p, kind)
    if target is None:
        return None
    if isinstance(target, formats.FormatSpec) and attempted is not None \
            and target.key == attempted.key and target.key not in _MULTI_READER_FORMATS:
        return None                       # already tried as exactly that
    label = attempted.label if attempted is not None else "its extension's format"
    reason = f"it failed to open as {label}; the content is {KIND_LABELS.get(kind, kind)}"
    if error:
        reason += f" ({error.splitlines()[0][:200]})"
    return _record(OpenDecision(p, Outcome.RESCUED, target, extension, attempted, kind,
                                reason, rescue_of=attempted.key if attempted else None))
