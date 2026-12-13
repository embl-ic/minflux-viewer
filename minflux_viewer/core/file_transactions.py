"""Same-filesystem file publication with in-process destination serialization.

All members are prepared before publication. Handled replacement failures roll
back; this is not a multi-file OS transaction or a power-loss durability promise.
If restoration fails, backups are retained and their paths appear in the error.
"""

from __future__ import annotations

import os
import tempfile
import threading
import uuid
import weakref
from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack, contextmanager, suppress
from functools import wraps
from pathlib import Path
from typing import Any

_LOCK_GUARD = threading.Lock()
_LOCKS: weakref.WeakValueDictionary[str, Any] = weakref.WeakValueDictionary()

#: Windows' rename (MoveFileExW without MOVEFILE_REPLACE_EXISTING) refuses an
#: existing destination in the same file-system operation; POSIX rename replaces.
_RENAME_REFUSES_EXISTING = os.name == "nt"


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


def publish_new_directory(stage: Path, target: Path) -> None:
    """Publish a prepared directory without replacing another writer's output.

    Windows rename refuses an existing name atomically. POSIX rename can replace
    an empty directory, so first reserve the name with mkdir, then replace only
    that empty reservation. A failed publication removes only an empty directory:
    data another writer puts in the reservation is never recursively deleted.
    The POSIX reservation is briefly visible as an empty directory. This does not
    exclude a program that itself removes or replaces existing destinations.
    """
    if _RENAME_REFUSES_EXISTING:
        os.rename(stage, target)
        return
    target.mkdir(mode=0o700)
    published = False
    try:
        os.rename(stage, target)
        published = True
    finally:
        if not published:
            with suppress(OSError):
                target.rmdir()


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
                    directory = Path(tempfile.mkdtemp(prefix=".mfv-save-", dir=target.parent))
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
