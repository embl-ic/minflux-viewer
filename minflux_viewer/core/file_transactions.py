"""Same-filesystem file publication with in-process destination serialization.

All members are prepared before publication. Handled replacement failures roll
back; this is not a multi-file OS transaction or a power-loss durability promise.
If restoration fails, backups are retained and their paths appear in the error.

Directory publication destroys nothing it cannot show to be its own. A
directory is recorded as a DirectoryPin before it is moved or removed and is
checked against that record before, during and after each step; whatever does
not match is left in place and reported.
"""

from __future__ import annotations

import dataclasses
import errno
import logging
import os
import shutil
import stat
import threading
import time
import uuid
import weakref
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import ExitStack, contextmanager, suppress
from functools import wraps
from pathlib import Path
from time import sleep
from types import TracebackType
from typing import Any

_LOG = logging.getLogger(__name__)
_LOCK_GUARD = threading.Lock()
_LOCKS: weakref.WeakValueDictionary[str, Any] = weakref.WeakValueDictionary()

#: Windows' rename (MoveFileExW without MOVEFILE_REPLACE_EXISTING) refuses an
#: existing destination in the same file-system operation; POSIX rename replaces.
_RENAME_REFUSES_EXISTING = os.name == "nt"
#: Sleeps between attempts of a move that Windows denies: 1 s in total.
_DIRECTORY_RETRY_DELAYS = (0.005, 0.015, 0.04, 0.08, 0.16, 0.3, 0.4)
#: Windows errors of replacing a file while another program has the old file
#: (access denied) or the new one (sharing violation) open.
_TRANSIENT_REPLACE_ERRORS = (5, 32)
#: Windows errors of a removal that a reader briefly holding a file causes:
#: access denied, sharing violation, directory not empty (delete pending).
_TRANSIENT_REMOVAL_ERRORS = (5, 32, 145)
#: FILE_ATTRIBUTE_REPARSE_POINT: a junction or other link, which is never followed.
_REPARSE_POINT = 0x400


class DirectoryChangedError(OSError):
    """The directory at a name is no longer the one this operation recorded."""

    #: Where an object moved by mistake was left when it could not be moved back.
    left_at: Path | None = None


def publish_new(stage: Path, target: Path) -> None:
    """Move the prepared file *stage* to *target*, never replacing anything.

    The existence check and the move are one file-system operation, so a file
    or directory another process creates at *target* at any moment before it
    is never replaced: ``FileExistsError`` is raised and *stage* stays where it
    was. Windows renames without replacement; POSIX hard-links (``link`` fails
    on an existing name) and then removes *stage*. If ``link`` fails for any
    other reason (no hard links on some network and FAT file systems), the
    name is reserved with ``O_CREAT | O_EXCL`` and only that reservation is
    replaced; a real problem then surfaces from the reservation itself. As
    everywhere here, a program that itself overwrites existing files is not
    excluded: whatever it writes into the reservation before the replace is lost.

    Once *target* is published this returns normally, even if *stage* could
    not be removed; the caller's clean-up removes it then.
    """
    if _RENAME_REFUSES_EXISTING:
        os.rename(stage, target)
        return
    try:
        os.link(stage, target)
    except FileExistsError:
        raise
    except OSError:
        # No hard links here -- or another problem, which the reservation reports.
        os.close(os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
        replaced = False
        try:
            os.replace(stage, target)
            replaced = True
        finally:
            if not replaced:
                Path(target).unlink(missing_ok=True)
        return
    with suppress(OSError):                     # published; the caller's clean-up retries
        os.unlink(stage)


def _file_state(path: Path) -> tuple[Any, ...] | None:
    """What stands at *path*, to tell whether it changes; None if nothing does."""
    try:
        info = os.lstat(path)
    except OSError:
        return None
    return _kind(info), _identity(info), info.st_size, info.st_mtime_ns


def replace_file(stage: Path, target: Path) -> None:
    """Move the prepared file *stage* to *target*, replacing the file that is there.

    On Windows a program that has one of the two files open for a moment, such
    as an indexer or virus scanner, denies this. Only that denial is retried,
    for at most one second of sleeps, and only while both names still hold what
    they held at the first denial: waiting never replaces a file that arrived
    in the meantime. Any other error, and the last denial, propagate, and
    *target* keeps its file.
    """
    before: tuple[Any, Any] | None = None
    for delay in (*_DIRECTORY_RETRY_DELAYS, None):
        try:
            os.replace(stage, target)
            return
        except PermissionError as exc:
            if (delay is None or not _RENAME_REFUSES_EXISTING or os.path.isdir(target)
                    or getattr(exc, "winerror", None) not in _TRANSIENT_REPLACE_ERRORS):
                raise
            if before is None:
                before = _file_state(stage), _file_state(target)
            sleep(delay)
            if (_file_state(stage), _file_state(target)) != before:
                raise


def _identity(info: os.stat_result) -> tuple[int, int, int] | None:
    """Type, volume and file ID of an unfollowed stat; None where the file
    system reports no file ID."""
    if not info.st_ino:
        return None
    return stat.S_IFMT(info.st_mode), info.st_dev, info.st_ino


def _kind(info: os.stat_result) -> str:
    """'d' directory, 'f' file, 'l' link or other reparse point (never
    followed), 'o' anything else."""
    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & _REPARSE_POINT:
        return "l"
    if stat.S_ISDIR(info.st_mode):
        return "d"
    return "f" if stat.S_ISREG(info.st_mode) else "o"


@dataclasses.dataclass(frozen=True)
class DirectoryPin:
    """A directory as recorded, which every later step checks before touching it.

    ``identity`` is its own type, volume and file ID, ``children`` the file IDs
    of its top-level entries, and ``entries`` every entry below it by relative
    path, as (kind, size, modification time in ns); directories record neither
    size nor time. A directory's own file ID can change when FAT or exFAT
    renames it, but the IDs of the entries inside it do not, so after a rename
    the directory is recognised by its entries' IDs and the complete entry list.
    """

    identity: tuple[int, int, int] | None
    children: Mapping[str, int]
    entries: Mapping[str, tuple[str, int, int]]


def pin_directory(path: Path, *, deep: bool = True) -> DirectoryPin | None:
    """Record the directory *path*; None if it is not a readable directory.

    Links and junctions are recorded and never followed. With ``deep=False``
    only the top level is listed (the check between two retries).
    """
    try:
        own = os.lstat(path)
    except OSError:
        return None
    if _kind(own) != "d":
        return None
    entries: dict[str, tuple[str, int, int]] = {}
    children: dict[str, int] = {}
    pending = [("", os.fspath(path))]
    try:
        while pending:
            prefix, folder = pending.pop()
            with os.scandir(folder) as listing:
                for entry in listing:
                    info = entry.stat(follow_symlinks=False)
                    kind = _kind(info)
                    relative = prefix + entry.name
                    if kind == "d":
                        entries[relative] = ("d", 0, 0)
                        if deep:
                            pending.append((relative + "/", entry.path))
                    else:
                        entries[relative] = (kind, info.st_size, info.st_mtime_ns)
                    if not prefix:
                        with suppress(OSError):     # no file ID: its entry is still compared
                            if inode := entry.inode():
                                children[entry.name] = inode
    except OSError:
        return None
    return DirectoryPin(_identity(own), children, entries)


def _verified(path: Path, pin: DirectoryPin, *, moved: bool = False,
              partial: bool = False, deep: bool = True) -> DirectoryPin | None:
    """The current record of *path* if it is still the directory in *pin*.

    *moved*: it was renamed since *pin* was taken, so its own file ID is not
    compared (see DirectoryPin); its entries must keep theirs. *partial*:
    recorded entries may be gone (a removal in progress), but none may be new
    or different. ``deep=False`` compares only the top level.
    """
    current = pin_directory(path, deep=deep)
    if current is None:
        return None
    if (not moved and pin.identity is not None and current.identity is not None
            and pin.identity != current.identity):
        return None
    for name, inode in current.children.items():
        recorded = pin.children.get(name)
        if recorded is not None and recorded != inode:
            return None
    expected = pin.entries if deep else {
        name: value for name, value in pin.entries.items() if "/" not in name}
    if partial:
        if any(expected.get(name) != value for name, value in current.entries.items()):
            return None
    elif dict(current.entries) != dict(expected):
        return None
    return current


def _require_recorded(source: Path, pin: DirectoryPin) -> None:
    """Raise DirectoryChangedError, saying which, unless *source* is still the
    directory recorded in *pin*."""
    if _verified(source, pin) is not None:
        return
    if not os.path.lexists(source):
        raise DirectoryChangedError(
            f"{source} is gone: another program moved or removed it after this "
            "operation recorded it; nothing was moved.")
    raise DirectoryChangedError(
        f"{source} was replaced by another program, or changed, after this "
        "operation recorded it; nothing was moved.")


def _move(source: Path, target: Path, pin: DirectoryPin) -> None:
    """Rename the directory *source*, still the one in *pin*, to the vacant *target*.

    Nothing is moved, and DirectoryChangedError is raised, if *source* no
    longer holds what *pin* recorded. On Windows a reader briefly holding a
    file inside *source* open, such as an indexer or virus scanner, denies the
    whole move with ERROR_ACCESS_DENIED. Only that denial is retried, for at
    most one second of sleeps, while *target* is vacant and only if *source*
    has a file ID; after each sleep *source* must still be the recorded
    directory. Windows can report that denial even when *target* is taken; the
    move can then never succeed, so FileExistsError is raised from it. Any
    other error, and the last denial, propagate.
    """
    _require_recorded(source, pin)
    for delay in (*_DIRECTORY_RETRY_DELAYS, None):
        try:
            os.rename(source, target)
            return
        except PermissionError as exc:
            if not _RENAME_REFUSES_EXISTING or getattr(exc, "winerror", None) != 5:
                raise
            if os.path.lexists(target):
                raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST),
                                      str(target)) from exc
            if delay is None or pin.identity is None:
                raise
            sleep(delay)
            if _verified(source, pin, deep=False) is None:
                raise DirectoryChangedError(
                    f"{source} was replaced by another program, or changed, while its "
                    "move was being retried; nothing was moved.") from exc


def move_aside(source: Path, target: Path, pin: DirectoryPin) -> DirectoryPin:
    """Move the directory *source*, recorded as *pin*, to the private name *target*.

    Returns its record at *target*. The rename is checked as described for
    _move. Afterwards *target* must hold exactly what *pin* recorded, with the
    same file IDs for its top-level entries; anything else was put at *source*
    by another program in the instant before the rename. That object goes back
    to *source* if the name is still vacant, otherwise it stays at *target*,
    and DirectoryChangedError says where it is (``left_at``). Nothing is
    deleted.
    """
    _move(source, target, pin)
    moved = _verified(target, pin, moved=True)
    if moved is not None:
        return moved
    try:
        os.rename(target, source)
    except OSError as exc:
        error = DirectoryChangedError(
            f"{source} was replaced by another program just before it was moved; "
            f"the object that was moved instead is at {target}.")
        error.left_at = target
        raise error from exc
    raise DirectoryChangedError(
        f"{source} was replaced by another program just before it was moved; that "
        "object was moved back and nothing was changed.")


def install_directory(staged: Path, target: Path, pin: DirectoryPin) -> DirectoryPin:
    """Move the prepared directory *staged* to the vacant name *target*; return its record.

    Nothing is ever replaced. Windows' rename refuses any existing name, file
    or directory, in the same file-system operation (``os.replace`` would
    replace a file there). POSIX rename can replace an empty directory, so the
    name is first reserved with mkdir and only that empty reservation is
    replaced; a failed publication removes only an empty directory. The
    rename is checked as described for _move. Afterwards *target* must hold
    what *pin* recorded. If another program has put a different object there
    in the meantime, that object is left in place, neither moved nor removed,
    and DirectoryChangedError says so.
    """
    if _RENAME_REFUSES_EXISTING:
        _move(staged, target, pin)
    else:
        _require_recorded(staged, pin)
        target.mkdir(mode=0o700)
        published = False
        try:
            os.rename(staged, target)
            published = True
        finally:
            if not published:
                with suppress(OSError):
                    target.rmdir()
    installed = _verified(target, pin, moved=True)
    if installed is None:
        raise DirectoryChangedError(
            f"Another program put a different object at {target} right after this "
            "operation moved its own there; that object was left in place.")
    return installed


def publish_new_directory(stage: Path, target: Path,
                          pin: DirectoryPin | None = None) -> DirectoryPin:
    """Publish a prepared directory without replacing another writer's output.

    *pin* records *stage* (taken now if omitted); see install_directory.
    """
    if pin is None:
        pin = pin_directory(stage)
        if pin is None:
            raise NotADirectoryError(errno.ENOTDIR, os.strerror(errno.ENOTDIR), str(stage))
    return install_directory(stage, target, pin)


#: A prepared directory moved to a vacant name (the batch commit).
move_staged_directory = publish_new_directory


def _kept(path: Path, reason: object) -> str:
    message = f"Could not remove {path} ({reason}); it was left in place."
    _LOG.warning("%s", message)
    return message


def _remove_recorded(path: Path, pin: DirectoryPin) -> None:
    """Delete exactly the entries *pin* recorded below *path*, then *path*.

    Each file is checked just before it is removed. Directories go last,
    deepest first, and only once empty: rmdir refuses a directory holding
    anything another program added, which therefore survives together with
    every directory above it.
    """
    for relative, (kind, size, mtime) in pin.entries.items():
        if kind == "d":
            continue
        item = os.path.join(path, *relative.split("/"))
        try:
            info = os.lstat(item)
        except FileNotFoundError:
            continue
        if (_kind(info), info.st_size, info.st_mtime_ns) != (kind, size, mtime):
            raise DirectoryChangedError(f"{item} was changed by another program.")
        os.unlink(item)
    folders = sorted((name for name, (kind, _size, _mtime) in pin.entries.items()
                      if kind == "d"), key=lambda name: name.count("/"), reverse=True)
    for relative in folders:
        with suppress(FileNotFoundError):
            os.rmdir(os.path.join(path, *relative.split("/")))
    os.rmdir(path)


def discard_directory(path: Path, pin: DirectoryPin) -> str | None:
    """Remove the directory *path*, recorded as *pin*, and nothing else; never raise.

    Before each attempt *path* must still be the recorded directory: the same
    file ID and nothing that *pin* does not hold (recorded entries may already
    be gone). Only the recorded entries are then removed (see
    _remove_recorded). On Windows a reader briefly holding a file is waited out
    for one second of sleeps. Returns None once *path* is gone, otherwise a
    message naming what was left in place (also logged as a warning).
    """
    reason: object = None
    for delay in (*_DIRECTORY_RETRY_DELAYS, None):
        if not os.path.lexists(path):
            return None
        if _verified(path, pin, partial=True) is None:
            return _kept(path, "it no longer holds only what this operation recorded")
        try:
            _remove_recorded(path, pin)
            return None
        except DirectoryChangedError as exc:
            return _kept(path, exc)
        except OSError as exc:
            reason = exc
            if (delay is None or not _RENAME_REFUSES_EXISTING
                    or getattr(exc, "winerror", None) not in _TRANSIENT_REMOVAL_ERRORS):
                break
        time.sleep(delay)
    return _kept(path, reason)


def retire_directory(path: Path, pin: DirectoryPin, discard: Path) -> str | None:
    """Remove a recorded directory that a completed operation no longer needs.

    It is first renamed to the private name *discard* (see move_aside), so a
    removal that stops part-way never leaves a partial copy under its old
    name; if that rename fails, *path* stays complete. Never raises; returns a
    message naming anything left in place (also logged as a warning).
    """
    try:
        moved = move_aside(path, discard, pin)
    except OSError as exc:
        message = f"Did not remove {path} ({exc})."
        _LOG.warning("%s", message)
        return message
    return discard_directory(discard, moved)


def _discard_unsealed(path: Path, made: os.stat_result) -> str | None:
    """Remove a staging folder whose contents were never recorded.

    That is a failure while they were being prepared. The folder is removed as
    a whole, but only while it is still the one this operation created.
    """
    reason: object = None
    for delay in (*_DIRECTORY_RETRY_DELAYS, None):
        try:
            current = os.lstat(path)
        except FileNotFoundError:
            return None
        except OSError as exc:
            return _kept(path, exc)
        if _kind(current) != "d" or _identity(current) != _identity(made):
            return _kept(path, "it is no longer the folder this operation created")
        try:
            shutil.rmtree(path)
            return None
        except FileNotFoundError:
            return None
        except OSError as exc:
            reason = exc
            if (delay is None or not _RENAME_REFUSES_EXISTING
                    or getattr(exc, "winerror", None) not in _TRANSIENT_REMOVAL_ERRORS):
                break
        time.sleep(delay)
    return _kept(path, reason)


def make_staging_directory(parent: Path, prefix: str) -> Path:
    """Create a new, uniquely named folder in *parent* with the access rights *parent* gives.

    For anything that is moved to the user's folder afterwards, because a moved
    file or folder keeps its rights. tempfile.mkdtemp makes a folder for its
    owner alone (on Windows since the security updates of 2024, for example
    Python 3.12.4), so a file saved through it to a shared folder could not be
    opened by anyone else there.
    """
    parent = Path(os.path.abspath(parent))
    while True:
        path = parent / f"{prefix}{uuid.uuid4().hex[:8]}"
        with suppress(FileExistsError):
            path.mkdir()
            return path


class StagingDirectory:
    """A private directory beside a destination, removed when the block ends.

    seal() records the prepared contents; clean-up then removes exactly those
    entries (see discard_directory), and whatever another program adds
    survives. Before sealing, the folder is removed as a whole while it is
    still the one this object created. Clean-up never replaces the exception
    that ended the block: a directory that cannot be removed is named in a
    note on that exception (Python 3.11+) and in a logged warning. Whoever
    fills the folder must not delete and recreate it, or it is no longer known.
    """

    def __init__(self, parent: Path, prefix: str) -> None:
        self.path = make_staging_directory(parent, prefix)
        self._made = os.lstat(self.path)
        self._sealed: DirectoryPin | None = None

    def seal(self) -> DirectoryPin:
        """Record the prepared contents; return their record."""
        pin = pin_directory(self.path)
        if pin is None:
            raise NotADirectoryError(errno.ENOTDIR, os.strerror(errno.ENOTDIR), str(self.path))
        self._sealed = pin
        return pin

    def __enter__(self) -> Path:
        return self.path

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
                 traceback: TracebackType | None) -> None:
        if self._sealed is not None:
            leftover = discard_directory(self.path, self._sealed)
        else:
            leftover = _discard_unsealed(self.path, self._made)
        add_note = getattr(exc, "add_note", None)
        if leftover is not None and add_note is not None:
            add_note(leftover)


@contextmanager
def destination_locks(paths: Iterable[Path]) -> Iterator[None]:
    """Serialize resolved file/directory destinations in this process only."""
    with _LOCK_GUARD:
        locks = []
        for key in sorted({os.path.normcase(str(Path(p).resolve())) for p in paths}):
            lock = _LOCKS.get(key)
            if lock is None:
                lock = threading.RLock()
                _LOCKS[key] = lock
            locks.append(lock)
    with ExitStack() as stack:
        for lock in locks:
            stack.enter_context(lock)
        yield


@contextmanager
def file_transaction(paths: Iterable[Path], *, protected: Iterable[Path] = (),
                     overwrite: bool = True) -> Iterator[dict[Path, Path]]:
    """Yield same-basename staged paths, then publish with recoverable rollback.

    Locks cover preparation through cleanup; external writers are not excluded.
    ``overwrite=False`` refuses existing destinations (and links or junctions at
    their names) before preparation, rechecks before publication, and publishes
    with :func:`publish_new`, which refuses atomically a destination that another
    process creates at the last moment (members already published are then
    rolled back). Names are not reserved while the members are prepared. The
    Zarr packages reuse :func:`publish_new`; directory stores use
    :func:`publish_new_directory` and their own staging/cleanup.
    """
    originals = list(paths)
    resolved = {path: path.resolve() for path in originals}
    if len(set(resolved.values())) != len(originals):
        raise ValueError("Transaction destinations must be distinct.")
    stages: dict[Path, Path] = {}
    directories: dict[Path, Path] = {}
    backups: dict[Path, Path] = {}
    published: list[Path] = []
    committed = False
    with destination_locks([*resolved.values(), *protected]):
        if not overwrite:
            for original in originals:
                # Anything at the name, including a link or junction (even a
                # dangling one, which resolve() would follow), is refused.
                if os.path.lexists(original):
                    raise FileExistsError(original)
            for target in resolved.values():
                if target.exists():
                    raise FileExistsError(target)
        try:
            for original, target in resolved.items():
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists() and not target.is_file():
                    raise IsADirectoryError(target)
                directory = directories.get(target.parent)
                if directory is None:
                    directory = make_staging_directory(target.parent, ".mfv-save-")
                    directories[target.parent] = directory
                stage = directory / original.name
                if stage in stages.values():
                    raise ValueError("Transaction aliases have conflicting output basenames.")
                stages[original] = stage
            yield stages
            if any(not stage.is_file() for stage in stages.values()):
                raise FileNotFoundError("A transaction member was not prepared.")
            if not overwrite:
                for target in resolved.values():
                    if target.exists():
                        raise FileExistsError(target)
            for original, target in resolved.items():
                if not overwrite:
                    publish_new(stages[original], target)
                    published.append(target)
                    continue
                if target.exists():
                    backup = stages[original].parent / (uuid.uuid4().hex + ".backup")
                    os.replace(target, backup)
                    backups[target] = backup
                os.replace(stages[original], target)
                published.append(target)
            committed = True
        finally:
            failures = []
            if not committed:
                for target in reversed(list(resolved.values())):
                    try:
                        if target in backups:
                            os.replace(backups[target], target)
                        elif target in published:
                            target.unlink(missing_ok=True)
                    except OSError as exc:
                        failures.append(f"{target}: {exc}; backup={backups.get(target)}")
            for stage in stages.values():
                stage.unlink(missing_ok=True)
            if committed:
                for backup in backups.values():
                    backup.unlink(missing_ok=True)
            for directory in directories.values():
                if not any(directory.iterdir()):
                    directory.rmdir()
            if failures:
                raise OSError("Export rollback failed; recovery files retained: " + "; ".join(failures))


def atomic_file_writer(writer: Callable[..., Any]) -> Callable[..., Any]:
    """Protect a single-path serializer, including direct/internal callers."""
    @wraps(writer)
    def write(path: Path, *args: Any, **kwargs: Any) -> Any:
        path = Path(path)
        with file_transaction([path]) as stages:
            return writer(stages[path], *args, **kwargs)
    return write
