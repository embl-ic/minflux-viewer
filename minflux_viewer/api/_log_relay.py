"""Write viewer Log entries from any thread (Qt; imported only by the facade).

``AppState.log`` belongs to the GUI thread. A relay created there forwards
entries emitted from a worker through a queued signal, so they reach the Log
once the GUI thread is free. Kept out of :mod:`minflux_viewer.api.io`, which
must import without Qt.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot


class LogRelay(QObject):
    """Create on the GUI thread; :meth:`log` may be called from any thread."""

    _post = pyqtSignal(str, str)

    def __init__(self, deliver: Callable[[str, str], Any]) -> None:
        super().__init__()
        self._deliver_to = deliver
        self._post.connect(self._deliver)

    def log(self, message: str, level: str = "INFO") -> None:
        self._post.emit(str(message), str(level))

    @pyqtSlot(str, str)
    def _deliver(self, message: str, level: str) -> None:
        self._deliver_to(message, level)
