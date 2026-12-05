"""What a folder means wherever the application accepts one: one template,
declared separately for every case.

Opening every file and sub-folder of a folder is neither safe nor useful, so no
entry point does it. Each place that takes a folder declares a
:class:`FolderPolicy`:

* **purpose** -- open-data, batch-convert, discover-code, location, output;
* **depth** -- 0: the folder is itself the item; 1: its direct children;
  ``None``: every level, only ever by an explicit per-run choice;
* **which files** count (by extension; a folder scan never reads unknown files
  to guess what they are), and **which sub-folders are items** rather than
  containers (a ``.zarr`` store);
* **system files are always skipped** (:func:`is_system_entry`: names starting
  with ``.`` -- macOS ``._*`` companions and ``.DS_Store`` among them --
  ``__MACOSX``, ``Thumbs.db``, ``desktop.ini``, Office ``~$`` lock files);
* **links are not followed** (symbolic links, Windows junctions);
* a **limit** above which the user confirms, and a **report**: what was
  taken, and what was skipped and why.

:func:`scan_folder` applies a policy and returns a :class:`FolderScan`.
:data:`FOLDER_CASES` lists every case in the application, including those
whose own scanner predates this module (``owner`` names it), so the whole
inventory is in one place.

Qt-free and pure.
"""

from __future__ import annotations

import os
import stat
from dataclasses import dataclass, field
from pathlib import Path

from . import formats

__all__ = [
    "FolderPolicy", "FolderScan", "scan_folder", "is_system_entry", "is_link",
    "MAIN_WINDOW_FOLDER", "MSR_READER_PICK", "MSR_READER_BATCH", "FOLDER_CASES",
]

_SYSTEM_NAMES = frozenset({"__macosx", "thumbs.db", "desktop.ini", "$recycle.bin",
                           "system volume information"})
#: ``FILE_ATTRIBUTE_REPARSE_POINT``: a Windows junction or symbolic link.
_REPARSE_POINT = 0x400


def is_system_entry(name: str) -> bool:
    """A hidden or operating-system entry no folder scan takes."""
    lowered = name.lower()
    return name.startswith((".", "~$")) or lowered in _SYSTEM_NAMES


def is_link(path: Path) -> bool:
    """A symbolic link or a Windows junction (never followed by a scan)."""
    try:
        info = path.lstat()
    except OSError:
        return False
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & _REPARSE_POINT)


@dataclass(frozen=True)
class FolderPolicy:
    """How one entry point treats a folder. See the module docstring."""

    name: str
    purpose: str                       # open-data | batch-convert | discover-code | location | output
    depth: int | None                  # 0 item, 1 children, None every level (opt-in)
    extensions: frozenset[str] = frozenset()
    #: Sub-folders that are items, by suffix (``.zarr``) ...
    item_dir_suffixes: frozenset[str] = frozenset()
    #: ... and by content: a folder holding this application's Zarr store.
    item_dirs_by_content: bool = False
    skip_system: bool = True
    follow_links: bool = False
    #: Above this many items the user confirms (open-data); ``None``: no limit.
    confirm_above: int | None = None
    #: Entries looked at before a scan stops (reported as truncated).
    max_entries: int = 100_000
    #: The function that scans for this case when it is not :func:`scan_folder`.
    owner: str = ""
    notes: str = ""


@dataclass
class FolderScan:
    """What :func:`scan_folder` found."""

    root: Path
    files: list[Path] = field(default_factory=list)
    item_dirs: list[Path] = field(default_factory=list)
    #: ``(path, reason)`` for everything not taken.
    skipped: list[tuple[Path, str]] = field(default_factory=list)
    truncated: bool = False

    @property
    def items(self) -> list[Path]:
        """Item folders and files, in one sorted list."""
        return sorted(self.item_dirs + self.files, key=lambda p: str(p).casefold())

    def skipped_summary(self, *, limit: int = 12) -> list[str]:
        """One line per reason: the count and the first few names."""
        by_reason: dict[str, list[str]] = {}
        for path, reason in self.skipped:
            by_reason.setdefault(reason, []).append(path.name)
        lines = []
        for reason, names in by_reason.items():
            shown = ", ".join(names[:limit]) + (" …" if len(names) > limit else "")
            lines.append(f"{len(names)} {reason}: {shown}")
        return lines


def _extension(path: Path) -> str:
    """Compound-aware lower-case extension (``.zarr.zip`` before ``.zip``)."""
    suffixes = [s.lower() for s in path.suffixes]
    for count in range(len(suffixes), 0, -1):
        tail = "".join(suffixes[-count:])
        if count > 1 and tail in formats.supported_extensions():
            return tail
    return suffixes[-1] if suffixes else ""


def _is_item_dir(path: Path, policy: FolderPolicy) -> bool:
    if path.suffix.lower() in policy.item_dir_suffixes:
        return True
    if policy.item_dirs_by_content:
        from .open_resolution import is_viewer_zarr_store

        return is_viewer_zarr_store(path)
    return False


#: ``scan_folder(depth=...)`` default: the policy's own depth.
POLICY_DEPTH = -1


def scan_folder(root, policy: FolderPolicy, *, depth: int | None = POLICY_DEPTH
                ) -> FolderScan:
    """Apply *policy* to *root*. *depth* overrides the policy's own for one run
    (the MSR reader's "recursive" box). Entries are visited in a stable,
    case-insensitive order; nothing is opened or read beyond names, except a
    sub-folder's two Zarr marker files when ``item_dirs_by_content``."""
    root = Path(root)
    scan = FolderScan(root)
    limit = policy.depth if depth == POLICY_DEPTH else depth
    if limit == 0:
        if root.is_dir():
            scan.item_dirs.append(root)
        return scan
    visited = 0
    pending: list[tuple[Path, int]] = [(root, 1)]
    while pending:
        folder, level = pending.pop(0)
        try:
            entries = sorted(os.scandir(folder), key=lambda e: e.name.casefold())
        except OSError as exc:
            scan.skipped.append((folder, f"folder could not be read ({exc.strerror or exc})"))
            continue
        for entry in entries:
            visited += 1
            if visited > policy.max_entries:
                scan.truncated = True
                return scan
            path = Path(entry.path)
            if policy.skip_system and is_system_entry(entry.name):
                scan.skipped.append((path, "system or hidden entries"))
                continue
            if not policy.follow_links and is_link(path):
                scan.skipped.append((path, "links (not followed)"))
                continue
            try:
                is_dir = entry.is_dir()
            except OSError:
                scan.skipped.append((path, "unreadable entries"))
                continue
            if is_dir:
                if _is_item_dir(path, policy):
                    scan.item_dirs.append(path)
                elif limit is None or level < limit:
                    pending.append((path, level + 1))
                else:
                    scan.skipped.append((path, "sub-folders (not searched)"))
                continue
            if _extension(path) in policy.extensions:
                scan.files.append(path)
            else:
                scan.skipped.append((path, "files of other types (not considered)"))
    scan.files.sort(key=lambda p: str(p).casefold())
    scan.item_dirs.sort(key=lambda p: str(p).casefold())
    return scan


# ---------------------------------------------------------------------------
# Every case in the application
# ---------------------------------------------------------------------------
#: Dropping a folder on the main window, naming one on the command line, or
#: ``mfv.ui.drop_files`` with one: "open the data in it". Images, sequences and
#: scripts beside the data are listed, not opened (their ``folder_scan`` flag).
MAIN_WINDOW_FOLDER = FolderPolicy(
    name="Main window: dropped or named folder", purpose="open-data", depth=1,
    extensions=frozenset(formats.supported_extensions()),
    item_dir_suffixes=frozenset({".zarr"}), item_dirs_by_content=True,
    confirm_above=20,
    owner="ui.controllers.file_open_controller._route_path",
)
#: The MSR reader in single-file mode given a folder: one ``.msr`` to parse.
MSR_READER_PICK = FolderPolicy(
    name="MSR reader: one file from a folder", purpose="open-data", depth=1,
    extensions=frozenset({".msr", ".obf"}),
    owner="plugins.msr_reader.msr_reader_dialog.MsrReaderDialog.on_parse",
    notes="Exactly one file is parsed; with several the user picks which.",
)
#: The MSR reader's batch export: every ``.msr`` in the folder, every level
#: only when its "recursive" box is ticked.
MSR_READER_BATCH = FolderPolicy(
    name="MSR reader: batch export", purpose="batch-convert", depth=1,
    extensions=frozenset({".msr", ".obf"}),
    owner="plugins.msr_reader.msr_reader_dialog.MsrReaderDialog._find_msr_files",
    notes="Recursive only when ticked; an output folder inside the input tree is "
          "refused for a recursive run.",
)

FOLDER_CASES: tuple[FolderPolicy, ...] = (
    MAIN_WINDOW_FOLDER,
    FolderPolicy(
        name="A .zarr store (drop, command line, Recent)", purpose="open-data", depth=0,
        owner="core.minflux_zarr.load_minflux_zarr_project",
        notes="The folder is one dataset; the Zarr reader owns its structure. Also "
              "recognised by content when not named .zarr."),
    FolderPolicy(
        name="Drop on a Dataset Manager row", purpose="open-data", depth=0,
        item_dir_suffixes=frozenset({".zarr"}),
        owner="ui.controllers.file_open_controller.drop_file_on_dataset",
        notes="Only a .zarr folder is accepted (opened as a new dataset)."),
    FolderPolicy(
        name="ROI Manager / Filter dialog drop", purpose="open-data", depth=0,
        owner="ui.roi.roi_manager / ui.dialogs.filter_dialog",
        notes="Files only; a folder is refused while it is dragged."),
    MSR_READER_PICK,
    MSR_READER_BATCH,
    FolderPolicy(
        name="Script API: mfv.io.batch input", purpose="batch-convert", depth=None,
        follow_links=False, owner="core.batch_processing._files",
        notes="An explicit list; a folder input is one store, hashed in full. Links "
              "and non-regular files are refused, the inventory is capped at 100 000 "
              "files, and input and output may not overlap."),
    FolderPolicy(
        name="Script API: mfv.ui.choose_dir", purpose="location", depth=0,
        owner="api.ui.UiNamespace.choose_dir",
        notes="Returns the chosen path; the script decides what to read."),
    FolderPolicy(
        name="Plugin folders", purpose="discover-code", depth=1,
        extensions=frozenset({".py"}), owner="plugins.loader.scan_root",
        notes="Top-level .py files (not _ or . prefixed) and sub-folders holding a "
              "plugin.toml; nothing is imported while scanning, and code runs only "
              "after the folder is trusted."),
    FolderPolicy(
        name="Python packages folder", purpose="discover-code", depth=1,
        owner="core.user_libs.blocked_packages_in",
        notes="Entry names are checked against the blocklist; the folder joins the "
              "import path."),
    FolderPolicy(
        name="Preferences: default folder", purpose="location", depth=0,
        owner="ui.settings.preferences_dialog",
        notes="A starting location for file dialogs; nothing in it is read."),
    FolderPolicy(
        name="Output folders (Save, exports, MSR reader output)", purpose="output",
        depth=0, owner="ui.dialogs / plugins.msr_reader",
        notes="Written to, never scanned; collisions are checked before writing."),
)
