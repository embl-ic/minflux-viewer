"""Experimental, script-only writing of ``.msr`` files (API 1.6).

The viewer itself never saves to ``.msr``: those files are reserved for original
raw acquisitions. This module is the one supported route to the retained,
reverse-engineered writer, for a script that knowingly needs it -- in the
Script Editor, in a plugin, or in headless Python such as a Jupyter notebook.

Every call displays :class:`ExperimentalMsrExportWarning` before anything is
written, whatever the warning filters say, and passes the same text to the
caller's ``log``. Inside the viewer, ``mfv.io.save_msr_experimental`` also
writes it to the Log, from the GUI thread or from a worker.
"""

from __future__ import annotations

import sys
import warnings
from collections.abc import Callable, Iterable
from pathlib import Path
from types import FrameType
from typing import Any

from ..core.dataset import MinfluxDataset
from ..core.file_transactions import file_transaction

__all__ = [
    "EXPERIMENTAL_MSR_WARNING",
    "ExperimentalMsrExportWarning",
    "save_msr_experimental",
]

#: The text displayed on every call. The viewer Log shows the same words, so a
#: script's output and the Log cannot disagree about the risk.
EXPERIMENTAL_MSR_WARNING = (
    "EXPERIMENTAL and RISKY: save_msr_experimental() writes a .msr file with "
    "MINFLUX Viewer's reverse-engineered writer. The result is NOT an original "
    "acquisition: it holds the datasets' current canonical arrays, including "
    "any correction applied to them in this session, so its coordinates can "
    "differ from the instrument's. When the datasets came from a .msr that "
    "still exists, the copy keeps that acquisition's identity (dataset IDs, "
    "measurement and image stacks) and replaces only the MINFLUX data, so other "
    "tools cannot tell it from the original. Imspector and other software may "
    "fail to open it, or may present it as raw data. Keep the original "
    "acquisition unchanged and use MINFLUX Viewer Zarr (.zarr) for processed work."
)


class ExperimentalMsrExportWarning(UserWarning):
    """Displayed by every call of :func:`save_msr_experimental`."""


def save_msr_experimental(datasets: MinfluxDataset | Iterable[MinfluxDataset],
                          path: str | Path, *,
                          log: Callable[[str], Any] | None = None) -> Path:
    """Write *datasets* to a new ``.msr`` file. EXPERIMENTAL and risky.

    *datasets* is one dataset or a sequence of them (for example the channels
    of one overlay); every one becomes a MINFLUX stack of the same file, with
    its processing state stored inside it. Datasets sharing an acquisition ID
    (a duplicate, a crop, time channels) cannot share a file. When all of them
    came from one ``.msr`` that still exists, that file's container is copied
    and only the MINFLUX payloads are replaced; otherwise a minimal container
    that only this application reads is written.

    *log*, when given, receives the warning and the writer's note saying which
    container was produced; without it that note is not reported.

    *path* must end in ``.msr`` and must not exist: an existing file, such as
    the original acquisition, is never replaced. The file is staged beside the
    target and published only once complete. ROIs drawn in this session are not
    added; ROI records the dataset was loaded with travel in its metadata.

    Returns the path written. Raises ``TypeError``/``ValueError`` for invalid
    arguments and ``FileExistsError`` for an existing destination.
    """
    return _save(datasets, path, log=log, warn_log=log, caller=sys._getframe(1))


def _save(datasets: Any, path: str | Path, *, log: Callable[[str], Any] | None,
          warn_log: Callable[[str], Any] | None, caller: FrameType) -> Path:
    """Warn, validate, then write through a no-overwrite staged transaction."""
    _announce(caller, warn_log)
    members = _members(datasets)
    target = Path(path).expanduser()
    if target.suffix.lower() != ".msr":
        raise ValueError(f"save_msr_experimental writes .msr files only; got {str(path)!r}.")
    target = target.absolute()

    from ..msr.writer import write_datasets_msr

    with file_transaction([target], overwrite=False) as staged:
        write_datasets_msr(staged[target], members, log=log)
    if log is not None:
        log(f"[msr] experimental .msr written: {target}")
    return target


def _announce(caller: FrameType, log: Callable[[str], Any] | None) -> None:
    """Display the warning at the script's line, on every call.

    ``warnings.showwarning`` is called directly instead of ``warnings.warn``:
    the filters are bypassed on purpose, so neither the once-per-line registry
    (the Script Editor reuses one namespace per tab) nor a blanket
    ``filterwarnings("ignore")`` -- a common first notebook cell -- can hide it.
    It still goes through the warnings display hook, so the current
    ``sys.stderr`` (the Script Editor's output, a notebook cell) shows it, a
    replaced ``showwarning`` receives it, and ``catch_warnings(record=True)``
    or ``pytest.warns`` capture it.
    """
    warnings.showwarning(ExperimentalMsrExportWarning(EXPERIMENTAL_MSR_WARNING),
                         ExperimentalMsrExportWarning,
                         caller.f_code.co_filename, caller.f_lineno)
    if log is not None:
        log(f"WARNING: {EXPERIMENTAL_MSR_WARNING}")


def _members(datasets: Any) -> list[MinfluxDataset]:
    """One dataset or a non-empty sequence of distinct datasets."""
    if isinstance(datasets, MinfluxDataset):
        return [datasets]
    if isinstance(datasets, (str, bytes, Path)) or not isinstance(datasets, Iterable):
        raise TypeError("save_msr_experimental expects a dataset or a sequence of datasets.")
    members = list(datasets)
    if not members:
        raise ValueError("save_msr_experimental needs at least one dataset.")
    for member in members:
        if not isinstance(member, MinfluxDataset):
            raise TypeError(f"Not a MINFLUX dataset: {type(member).__name__}.")
    if len({id(member) for member in members}) != len(members):
        raise ValueError("The same dataset is listed more than once.")
    return members
