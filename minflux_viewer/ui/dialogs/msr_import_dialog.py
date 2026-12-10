# Delegate entirely to the full-featured MSR reader plugin dialog.
from minflux_viewer.plugins.msr_reader.msr_reader_dialog import (
    MsrReaderDialog,
    msr_available,
    msr_unavailable_message,
)
from minflux_viewer.plugins.msr_reader.msr_reader_dialog import (
    open_msr as _open_msr,
)
from minflux_viewer.plugins.msr_reader.workspace import MsrWorkspaceDialog


def open_msr(msr_path, state=None, parent=None, *, parsed=None, parse_log=(),
             parse_error=None, focus_key=None):
    return _open_msr(msr_path, state, parent, parsed=parsed, parse_log=parse_log,
                     parse_error=parse_error, focus_key=focus_key, dialog_class=MsrWorkspaceDialog)

__all__ = ["MsrReaderDialog", "open_msr", "msr_available", "msr_unavailable_message"]
