"""Public CPU file/batch API, also importable without a running viewer.

Use ``load``, ``save`` and ``batch`` directly in standalone Python, or the same
functions as ``mfv.io`` inside the viewer. No implicit GUI registration occurs.
``save_msr_experimental`` is the script-only, experimental ``.msr`` writer.
"""

import functools
import sys
import threading

from ..core.batch_processing import run_batch as batch
from ..core.dataset_io import load_dataset as load
from ..core.dataset_io import save_dataset as save
from . import msr_export as _msr_export
from . import msr_io as msr
from ._base import Namespace
from .msr_export import ExperimentalMsrExportWarning, save_msr_experimental

__all__ = ["Io", "load", "save", "batch", "msr",
           "save_msr_experimental", "ExperimentalMsrExportWarning"]


class Io(Namespace):
    """Detached synchronous I/O; submit CPU work via mfv.run.background in Qt."""

    name = "io"
    load = staticmethod(load)
    save = staticmethod(save)
    batch = staticmethod(batch)
    msr = msr
    ExperimentalMsrExportWarning = ExperimentalMsrExportWarning

    def __init__(self, facade) -> None:
        super().__init__(facade)
        # Built where the facade is built (the GUI thread), so that a call from
        # a worker can still reach the Log. Qt is imported here, not at module
        # level: standalone ``api.io`` never constructs this namespace.
        self._log_relay = None
        if threading.current_thread() is threading.main_thread():
            from ._log_relay import LogRelay

            self._log_relay = LogRelay(lambda message, level: self._state.log(message, level))

    def save_msr_experimental(self, datasets, path, *, log=None):
        """Write *datasets* to a new ``.msr``. EXPERIMENTAL and risky.

        The standalone function of the same name, plus the viewer Log: the
        warning is always logged at WARN -- directly on the GUI thread, relayed
        to it from a worker -- and without *log* the writer's note goes to the
        Log at INFO.
        """
        viewer_log = self._viewer_log
        viewer_log(_msr_export.EXPERIMENTAL_MSR_WARNING, "WARN")
        notes = log if log is not None else functools.partial(viewer_log, level="INFO")
        return _msr_export._save(datasets, path, log=notes, warn_log=log,
                                 caller=sys._getframe(1))

    def _viewer_log(self, message: str, level: str = "INFO") -> None:
        """The viewer Log from any thread: direct on the GUI thread, else relayed."""
        if threading.current_thread() is threading.main_thread():
            self._state.log(message, level)
        elif self._log_relay is not None:
            self._log_relay.log(message, level)
