"""
Entry point.

Run with::

    python -m minflux_viewer            # from source tree
    minflux-viewer                      # after  poetry install
    minflux-viewer /path/to/data.mat    # open file on launch
"""

from __future__ import annotations

import sys


def _set_macos_application_name(name: str) -> None:
    """Override the Python launcher's bundle name before Cocoa/Qt reads it.

    This changes only this process's in-memory metadata, never Python's plist.
    Frozen builds also carry the name in their own Info.plist.
    """
    if sys.platform != "darwin":
        return

    import ctypes

    cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
    cf.CFBundleGetMainBundle.argtypes = []
    cf.CFBundleGetMainBundle.restype = ctypes.c_void_p
    cf.CFBundleGetInfoDictionary.argtypes = [ctypes.c_void_p]
    cf.CFBundleGetInfoDictionary.restype = ctypes.c_void_p
    cf.CFStringCreateWithCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
    cf.CFStringCreateWithCString.restype = ctypes.c_void_p
    cf.CFDictionarySetValue.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    cf.CFDictionarySetValue.restype = None
    cf.CFRelease.argtypes = [ctypes.c_void_p]
    cf.CFRelease.restype = None

    bundle = cf.CFBundleGetMainBundle()
    info = cf.CFBundleGetInfoDictionary(bundle) if bundle else None
    if not info:
        return
    # kCFStringEncodingUTF8
    value = cf.CFStringCreateWithCString(None, name.encode("utf-8"), 0x08000100)
    if not value:
        return
    try:
        for key in (b"CFBundleName", b"CFBundleDisplayName"):
            key_ref = cf.CFStringCreateWithCString(None, key, 0x08000100)
            if key_ref:
                try:
                    cf.CFDictionarySetValue(info, key_ref, value)
                finally:
                    cf.CFRelease(key_ref)
    finally:
        cf.CFRelease(value)


def _install_file_open_record() -> None:
    """Show every file-opening decision in the Console window.

    ``core.open_resolution`` writes one INFO record per file opened, rescued,
    skipped or refused. Python's logging drops INFO without a handler, so one
    is attached here -- to **stdout**, which the Console keeps without popping
    up (any stderr write opens it, and a record per file must not).
    """
    import logging

    from .core.open_resolution import LOGGER_NAME

    logger = logging.getLogger(LOGGER_NAME)
    if any(getattr(h, "_mfv_file_open", False) for h in logger.handlers):
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
    handler._mfv_file_open = True  # type: ignore[attr-defined]
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


def main() -> int:
    _set_macos_application_name("MINFLUX Data Viewer")
    # Install stdout/stderr redirection ASAP so even early prints get captured
    from minflux_viewer.ui.tools.console_window import install_redirection

    install_redirection()
    _install_file_open_record()

    from PyQt6.QtCore import Qt
    from PyQt6.QtGui import QIcon
    from PyQt6.QtWidgets import QApplication

    from . import __version__, resource_path

    # pyqtgraph caches compiled GL shader programs globally, but GL program
    # objects are per-context. Without context sharing, a second GLViewWidget
    # (e.g. the scatter 3-D view opened after the volume/3-D view) reuses a
    # program handle that is invalid in its own context, and OpenGL raises
    # GL_INVALID_VALUE in glUseProgram. Sharing contexts makes the cached
    # programs valid everywhere. Must be set BEFORE the QApplication is created.
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts, True)
    # Keep the menu bar attached to the main window on platforms that support a
    # native/global menu bar (macOS, and some Linux desktop environments).
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_DontUseNativeMenuBar, True)

    app = QApplication(sys.argv)
    app.setApplicationName("MINFLUX Data Viewer")
    app.setApplicationDisplayName("MINFLUX Data Viewer")
    app.setApplicationVersion(__version__)
    app.setOrganizationName("EMBL-IC")
    app.setWindowIcon(QIcon(str(resource_path("icons", "minflux_viewer_logo.png"))))

    from minflux_viewer.ui.common.gpu_capabilities import probe_gpu_capabilities

    from .core.app_state import AppState
    from .ui.main_window import MainWindow, startup_paths_from_argv

    state = AppState()
    # Probe once after QApplication exists and before any GL-backed window is
    # offered. Attribute views consult this result instead of discovering a
    # missing driver only after the user has requested a multi-million-row draw.
    state.gpu_capabilities = probe_gpu_capabilities()
    window = MainWindow(state)
    window.show()

    # Data files named on the command line. route_paths (not _route_file) so a
    # directory is scanned exactly as dropping it is, AND so naming a data file
    # together with its _viewer_metadata.json applies the recipe with no
    # the command line is a batch, like a multi-file drop.
    window.route_paths(startup_paths_from_argv(sys.argv[1:]))

    exit_code = app.exec()

    # Give Qt one explicit cleanup turn before Python starts tearing down
    # module globals and local QWidget wrappers. This is especially helpful on
    # macOS, where late QObject/OpenGL destruction can otherwise surface as a
    # native "quit unexpectedly" dialog even after a normal user quit.
    try:
        window.deleteLater()
        app.processEvents()
    except RuntimeError:
        pass
    try:
        from minflux_viewer.ui.tools.console_window import restore_redirection
        restore_redirection()
    except Exception:
        pass
    return int(exit_code)


if __name__ == "__main__":
    sys.exit(main())
