"""Fiji-like Python script editor for local MINFLUX Viewer automation."""

from __future__ import annotations

import contextlib
import io
import os
import threading
import traceback
from pathlib import Path
from typing import cast

import numpy as np
from PyQt6.QtCore import QEvent, QRect, QSize, QStringListModel, Qt, QTimer, pyqtSignal, pyqtSlot
from PyQt6.QtGui import (
    QAction,
    QFont,
    QFontDatabase,
    QPainter,
    QPalette,
    QTextCursor,
    QTextDocument,
    QTextOption,
)
from PyQt6.QtWidgets import (
    QCompleter,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMenu,
    QMenuBar,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from minflux_viewer import __file__ as _package_file
from minflux_viewer.core.script_files import (
    MACRO_MARKER,
    SCRIPT_MARKER,
    read_script,
    script_kind,
    script_marker,
    write_script,
)
from minflux_viewer.scripting import install_runtime_module
from minflux_viewer.ui.tools.console_window import ConsoleWindow
from minflux_viewer.ui.tools.python_highlighter import PythonHighlighter

_DEFAULT_SCRIPT = SCRIPT_MARKER + "\n" + """import mfv
import numpy as np

ds = mfv.data.active()
print("Active dataset:", ds.name if ds is not None else "none")

if ds is not None:
    loc = mfv.data.loc(unit="nm", filtered=True)
    print(f"{len(loc)} localizations, attributes: {mfv.data.attr_names()[:8]}")
    mfv.view.render()
"""


_API_HELP = """MINFLUX Viewer scripting API 1.6

Scripts run inside the current viewer session. The runtime module `mfv` is
bound to the live application state, and is the same object a plugin receives
as its `ctx` argument.

Common pattern:

import mfv
import numpy as np

ds  = mfv.data.active()
loc = mfv.data.loc(unit="nm", filtered=True)
mfv.view.render()

NAMESPACES

mfv.data      datasets, attributes, coordinates, filters (read and write)
mfv.roi       regions of interest, masks, crops, points inside
mfv.results   the shared results table
mfv.plot      line / scatter / histogram / image windows
mfv.view      the dataset-owned viewer windows
mfv.ui        log, status, parameter dialogs, file pickers
mfv.run       background execution, progress, cancellation
mfv.journal   record a step so it reaches Generate Method Text
mfv.record    record viewer work as a reusable Python script
mfv.plugins   list plugins, write up or re-run their last run
mfv.io        detached single-dataset load/save and CPU batches

mfv.data

  datasets() | active() | get(ref) | index(ds) | properties()
  attr_names() | attr(name, itr="auto", vld_only=True, filtered=True)
  loc(unit="nm", filtered=True, transformed=False)
  add_attr(name, values) | create(xyz, tid=None, attrs=None)
  filter_mask() | filter_specs() | set_filter(specs, replace=True) | clear_filter()

  `itr` picks the iteration: "auto" (what the viewer shows -- cfr/efc at their
  effective iteration), "last", "effective", an int, or "sum"/"average".

mfv.roi

  list(region_only=False) | active() | selected() | select(rois)
  add(type, geometry, view="render") | remove(roi)
  mask(roi) | points_in(roi) | attr_in(roi, name) | crop(roi, exact_shape=True)
  geometry(roi) | bounds(roi)

mfv.view

  render() | scatter() | histogram() | attribute_plot(x=, y=, z=, c=)
  console() | script_editor() | snapshot(path) | refresh()

mfv.ui

  log(msg, level) | status(text, fraction)
  ask({"radius_nm": 25.0}) -> dict or None if cancelled
  choose_file() | choose_files() | choose_dir()
  drop_files(paths)  # replay an interactive OS file drop
  info(msg) | warn(msg) | error(msg) | confirm(msg) -> bool

mfv.run   -- long work belongs here, not on the GUI thread

  def work(task):
      for i, item in enumerate(items):
          task.check_cancelled()          # cooperative stop
          task.progress(i, len(items), "measuring")
      return result

  mfv.run.background(work, on_done=lambda r: mfv.ui.log(f"got {r}"))

  The worker must touch no Qt widget and no viewer state: capture what you need
  first, and apply the result in on_done, which runs on the GUI thread. The task
  appears in Help > Task Monitor with a working Request stop button.

mfv.journal

  mfv.journal.record("analysis", "Measured X", radius_nm=25)

  Records the run so it reaches the generated method text. Pass the parameters
  actually used, not the defaults.

mfv.record

  start(clear=True) | stop() | steps() | script(silent=False)
  step(code, gui_class="gui_free", summary="...")

  A plugin can contribute an exact replay statement while recording is active.
  gui_class is "gui_free", "gui_result" or "gui_only".

mfv.plugins

  list() | find(id) | method(id) | method_text(id) | last_run(id)
  run(id, answers={"min_locs": 10})

  run(answers=...) answers the plugin's next ask() dialog from the given
  values; keys it does not ask for are ignored, missing keys keep its defaults.

Compatibility

  mfv.io.load(path, apply_sidecar=False)
  mfv.io.save(ds, path, fmt="npy", content="raw", filter_mode="flag")
  mfv.io.batch(paths, output_dir, process, operation="my-tool@1", parameters={})
  mfv.io.msr.job().add_file(path).include("all").output(directory=out).convert()
  mfv.io.msr.read(path) is a context manager: entries, dataset(key), sequences(key),
  mbm(key), metadata(key), images and image(raw_index). It never registers datasets.
  MSR conversion uses existing-path conflicts (error/skip/overwrite), no receipts
  or content-verified resume. Use convert(progress=task.progress,
  check_cancelled=task.check_cancelled) inside mfv.run.background.
  mfv.io.save_msr_experimental(datasets, absolute_msr_path) is EXPERIMENTAL and risky:
  the result is not an original acquisition and may not open in Imspector.
  Every call shows the warning, whatever the warning filters, and logs it;
  it never replaces an existing file. The viewer's own menus do not save .msr.
  I/O is synchronous and detached: use run.background for GUI responsiveness.
  Batch is sequential, fail-fast, never overwrites, and supports hash-verified
  resume=True. Supply check_cancelled=task.check_cancelled, progress=task.progress.
  process(ds, parameters, check_cancelled) must touch no Qt/viewer state.
  view.volume() and view.lut() remain unavailable; use the render View menu/LUT dialog.

  mfv.get_active_dataset(), get_datasets(), get_dataset(), get_attr(),
  get_loc(), log(), show_console() and mfv.viewer.* all still work.

Notes

- Scripts are trusted local Python, not sandboxed.
- The script itself runs on the GUI thread; use mfv.run.background for the
  slow part rather than running the whole script off-thread, because only you
  know which part of it is free of Qt.
"""


_COMPLETION_MAP = {
    "mfv": [
        "data",
        "roi",
        "results",
        "plot",
        "view",
        "ui",
        "run",
        "journal",
        "record",
        "plugins",
        "io",
        "viewer",
        "ScriptError",
        "get_active_dataset()",
        "get_datasets()",
        "get_dataset()",
        "get_attr()",
        "get_loc()",
        "log()",
        "show_console()",
    ],
    "mfv.data": [
        "datasets()",
        "active()",
        "get()",
        "index()",
        "properties()",
        "attr_names()",
        "attr()",
        "loc()",
        "add_attr()",
        "create()",
        "filter_mask()",
        "filter_specs()",
        "set_filter()",
        "clear_filter()",
    ],
    "mfv.roi": [
        "list()",
        "active()",
        "selected()",
        "add()",
        "remove()",
        "select()",
        "mask()",
        "points_in()",
        "attr_in()",
        "crop()",
        "geometry()",
        "bounds()",
    ],
    "mfv.results": [
        "table()",
        "tables()",
        "close()",
        "close_all()",
    ],
    "mfv.plot": [
        "line()",
        "scatter()",
        "hist()",
        "image()",
        "close_all()",
    ],
    "mfv.view": [
        "render()",
        "scatter()",
        "histogram()",
        "attribute_plot()",
        "console()",
        "script_editor()",
        "snapshot()",
        "refresh()",
    ],
    "mfv.ui": [
        "log()",
        "status()",
        "ask()",
        "confirm()",
        "info()",
        "warn()",
        "error()",
        "choose_file()",
        "choose_files()",
        "choose_dir()",
        "drop_files()",
    ],
    "mfv.run": [
        "background()",
        "is_cancelled()",
        "active()",
    ],
    "mfv.journal": [
        "record()",
        "entries()",
    ],
    "mfv.record": [
        "start()",
        "stop()",
        "steps()",
        "script()",
        "step()",
    ],
    "mfv.plugins": [
        "list()",
        "find()",
        "run()",
        "method()",
        "method_text()",
        "last_run()",
    ],
    "mfv.io": ["load()", "save()", "batch()", "msr", "save_msr_experimental()",
               "ExperimentalMsrExportWarning"],
    "mfv.io.msr": ["job()", "read()", "from_config()"],
    "mfv.viewer": [
        "render()",
        "scatter()",
        "histogram()",
        "attribute_plot()",
    ],
    "np": [
        "array()",
        "asarray()",
        "column_stack()",
        "concatenate()",
        "isfinite()",
        "nanmean()",
        "nanmedian()",
        "nanstd()",
        "mean()",
        "median()",
        "std()",
        "min()",
        "max()",
        "histogram()",
        "where()",
        "unique()",
        "zeros()",
        "ones()",
        "linspace()",
        "arange()",
    ],
    "numpy": [
        "array()",
        "asarray()",
        "column_stack()",
        "concatenate()",
        "isfinite()",
        "nanmean()",
        "nanmedian()",
        "nanstd()",
        "mean()",
        "median()",
        "std()",
        "min()",
        "max()",
        "histogram()",
        "where()",
        "unique()",
        "zeros()",
        "ones()",
        "linspace()",
        "arange()",
    ],
}


def _is_failure_exit(exc: SystemExit) -> bool:
    """Whether a ``SystemExit`` means the script failed.

    ``sys.exit()``, ``sys.exit(0)`` and ``raise SystemExit("reason")`` are all
    ordinary early stops -- Python only treats a *non-zero integer* code as a
    failing exit, and a string code is a message, not a status.
    """
    code = exc.code
    return isinstance(code, int) and not isinstance(code, bool) and code != 0


def _stopped_message(exc: SystemExit) -> str:
    """The one line the output pane shows for a self-stopped script."""
    code = exc.code
    if code is None or code is False or code == 0:
        return ">>> Stopped\n"
    if _is_failure_exit(exc):
        return f">>> Stopped with exit code {code}\n"
    return f">>> Stopped: {code}\n"


def _project_scripts_directory() -> Path:
    """Return the ``scripts`` directory beside the application package."""
    return Path(_package_file).resolve().parent.parent / "scripts"


class _ScriptOutputStream(io.TextIOBase):
    """A running script's ``sys.stdout`` / ``sys.stderr``.

    ``contextlib.redirect_*`` installs it process-wide, so a worker thread (a
    background task, a warning shown from one, a plain ``threading.Thread``)
    writes to it as well -- and Qt widgets may only be touched from the GUI
    thread. Text from the thread that created the stream (the GUI thread) is
    shown at once through *callback*; text from any other thread goes to
    *post*, which queues it to the GUI thread. Such text appears when the GUI
    thread next processes events -- at the latest after the script returns.
    """

    def __init__(self, callback, post, *, is_err: bool = False) -> None:
        self._callback = callback
        self._post = post
        self._is_err = is_err
        self._owner = threading.get_ident()

    def write(self, text: str) -> int:
        if text:
            if threading.get_ident() == self._owner:
                self._callback(text, is_err=self._is_err)
            else:
                self._post(text, self._is_err)
        return len(text)

    def flush(self) -> None:
        return None


class _LineNumberArea(QWidget):
    """Paint surface kept beside a :class:`_ScriptCodeEdit` viewport."""

    def __init__(self, editor: _ScriptCodeEdit) -> None:
        super().__init__(editor)
        self._editor = editor
        self.setObjectName("scriptLineNumberArea")

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        return QSize(self._editor.line_number_area_width(), 0)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._editor.paint_line_number_area(event)


class _ScriptCodeEdit(QPlainTextEdit):
    """Plain-text code editor with a scrolling, active-line-aware gutter."""

    _RIGHT_PADDING = 7
    _LEFT_PADDING = 5

    #: Emitted after this editor's own palette changed (light/dark switch).
    #: Qt notifies a parent before its children re-resolve their palettes, so
    #: only the editor itself knows when its background is final.
    palette_changed = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._line_number_area = _LineNumberArea(self)

        self.blockCountChanged.connect(self._update_line_number_area_width)
        self.updateRequest.connect(self._update_line_number_area)
        self.cursorPositionChanged.connect(self._line_number_area.update)
        self._update_line_number_area_width()

    def line_number_area_width(self) -> int:
        """Return the gutter width required for the largest visible number."""
        digits = len(str(max(1, self.blockCount())))
        return (
            self._LEFT_PADDING
            + self.fontMetrics().horizontalAdvance("9") * digits
            + self._RIGHT_PADDING
        )

    def _update_line_number_area_width(self, _block_count: int = 0) -> None:
        self.setViewportMargins(self.line_number_area_width(), 0, 0, 0)

    def _update_line_number_area(self, rect: QRect, dy: int) -> None:
        if dy:
            self._line_number_area.scroll(0, dy)
        else:
            self._line_number_area.update(
                0,
                rect.y(),
                self._line_number_area.width(),
                rect.height(),
            )

        if rect.contains(self.viewport().rect()):
            self._update_line_number_area_width()

    def changeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().changeEvent(event)
        if event.type() == QEvent.Type.PaletteChange:
            self.palette_changed.emit()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        contents = self.contentsRect()
        self._line_number_area.setGeometry(
            QRect(
                contents.left(),
                contents.top(),
                self.line_number_area_width(),
                contents.height(),
            )
        )

    def paint_line_number_area(self, event) -> None:
        """Draw visible block numbers and emphasize the cursor's line."""
        painter = QPainter(self._line_number_area)
        palette = self.palette()
        painter.fillRect(
            event.rect(),
            palette.color(QPalette.ColorRole.AlternateBase),
        )

        current_block = self.textCursor().blockNumber()
        normal_font = self.font()
        active_font = QFont(normal_font)
        active_font.setBold(True)

        block = self.firstVisibleBlock()
        block_number = block.blockNumber()
        top = round(
            self.blockBoundingGeometry(block).translated(self.contentOffset()).top()
        )
        bottom = top + round(self.blockBoundingRect(block).height())

        while block.isValid() and top <= event.rect().bottom():
            if block.isVisible() and bottom >= event.rect().top():
                is_current = block_number == current_block
                painter.setFont(active_font if is_current else normal_font)
                painter.setPen(
                    palette.color(
                        QPalette.ColorRole.Text
                        if is_current
                        else QPalette.ColorRole.PlaceholderText
                    )
                )
                painter.drawText(
                    QRect(
                        self._LEFT_PADDING,
                        top,
                        self._line_number_area.width()
                        - self._LEFT_PADDING
                        - self._RIGHT_PADDING,
                        max(1, bottom - top),
                    ),
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                    str(block_number + 1),
                )

            block = block.next()
            top = bottom
            bottom = top + round(self.blockBoundingRect(block).height())
            block_number += 1


class _ScriptTab(QSplitter):
    """One document owns its text, output and execution globals."""

    def __init__(self, window, text: str, name: str) -> None:
        super().__init__(Qt.Orientation.Vertical, window)
        self.path: Path | None = None
        self.encoding = "utf-8"
        self.namespace: dict[str, object] = {}
        self.name = name
        self.placeholder = False
        self.editor = _ScriptCodeEdit(self)
        self.code_document = cast(QTextDocument, self.editor.document())
        self.editor.setPlainText(text)
        self.editor.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.code_document.setDefaultTextOption(QTextOption(Qt.AlignmentFlag.AlignLeft))
        self.editor.setFont(window._mono_font(10))
        self.editor._update_line_number_area_width()
        self.highlighter = PythonHighlighter(self.code_document, dark=self._is_dark())
        self.editor.palette_changed.connect(self._sync_palette)
        self.addWidget(self.editor)
        wrap = QWidget(self)
        layout = QVBoxLayout(wrap)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("Output", wrap))
        self.output = QPlainTextEdit(wrap)
        self.output.setReadOnly(True)
        self.output.setMaximumBlockCount(5000)
        self.output.setFont(window._mono_font(9))
        layout.addWidget(self.output)
        self.addWidget(wrap)
        self.setStretchFactor(0, 3)
        self.setStretchFactor(1, 1)

    def _is_dark(self) -> bool:
        return self.editor.palette().color(QPalette.ColorRole.Base).lightness() < 128

    def _sync_palette(self) -> None:
        self.highlighter.set_dark(self._is_dark())


class ScriptEditorWindow(QWidget):
    """Modeless Python editor with independent document tabs."""

    TAG = "script_editor_window"

    #: (tab, text, is_err) a non-GUI thread wrote to a script's output stream;
    #: delivered queued, so the text is shown on the GUI thread.
    _thread_output = pyqtSignal(object, str, bool)

    def __init__(self, state, parent=None) -> None:
        super().__init__(None)
        # Automatic connection: only non-GUI threads emit, and the slot lives on
        # this (GUI-thread) window, so Qt always queues it to the GUI thread.
        self._thread_output.connect(self._show_script_output)
        self._state = state
        self._parent_window = parent
        self._force_close = False
        self._completion_prefix = ""
        self._untitled = 0
        self._running = False
        self._file_actions: dict[str, QAction] = {}

        self.setWindowTitle("Script Editor")
        self.setWindowFlags(Qt.WindowType.Window)
        self.resize(920, 720)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)

        self._build_ui()
        self._install_completer()
        self._new_tab(_DEFAULT_SCRIPT).placeholder = True

    @property
    def _tab(self) -> _ScriptTab:
        return cast(_ScriptTab, self.tabs.currentWidget())

    def _tab_at(self, index: int) -> _ScriptTab:
        return cast(_ScriptTab, self.tabs.widget(index))

    @property
    def editor(self) -> _ScriptCodeEdit:
        return self._tab.editor

    @property
    def output(self) -> QPlainTextEdit:
        return self._tab.output

    @property
    def _path(self) -> Path | None:
        return self._tab.path

    @property
    def _encoding(self) -> str:
        return self._tab.encoding

    @property
    def _namespace(self) -> dict[str, object]:
        return self._tab.namespace

    @property
    def _highlighter(self):
        return self._tab.highlighter

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        menubar = QMenuBar(self)
        file_menu = QMenu("File", self)
        menubar.addMenu(file_menu)
        for label, slot, shortcut in (
            ("New Python Script", self._new_script, "Ctrl+N"),
            ("New MINFLUX Script", self._new_minflux_script, "Ctrl+Shift+N"),
            ("Open…", self._open_script, "Ctrl+O"),
            ("Save", self._save_script, "Ctrl+S"),
            ("Save As…", self._save_script_as, "Ctrl+Shift+S"),
            ("Close Tab", self._close_current_tab, "Ctrl+F4"),
        ):
            action = QAction(label, self)
            action.setShortcut(shortcut)
            action.triggered.connect(slot)
            file_menu.addAction(action)
            self._file_actions[shortcut] = action
        for label, slot, shortcut in (
            ("Next Tab", self._next_tab, "Ctrl+Tab"),
            ("Previous Tab", self._previous_tab, "Ctrl+Shift+Tab"),
        ):
            action = QAction(label, self)
            action.setShortcut(shortcut)
            action.triggered.connect(slot)
            file_menu.addAction(action)
            self._file_actions[shortcut] = action
        self.recent_menu = QMenu("Open Recent Scripts", self)
        file_menu.addMenu(self.recent_menu)
        self.recent_menu.aboutToShow.connect(self._populate_recent_scripts)
        self.recent_menu.setProperty("command_finder_exclude", True)
        templates = QMenu("Templates", self)
        menubar.addMenu(templates)
        templates.addAction("Process Folder…", self._process_folder_template)
        tools_menu = QMenu("Tools", self)
        menubar.addMenu(tools_menu)
        tools_menu.addAction("Macro Recorder…", self._show_recorder)
        tools_menu.addAction("Python Packages / Environments…", self._show_environment_help)
        root.setMenuBar(menubar)

        toolbar = QHBoxLayout()
        for label, slot in (
            ("New", self._new_script),
            ("Run", self._run_all),
            ("Run Selection", self._run_selection),
            ("Open...", self._open_script),
            ("Save", self._save_script),
            ("Save As...", self._save_script_as),
            ("Clear Output", self._clear_output),
            ("API Help", self._show_api_help),
        ):
            button = QPushButton(label)
            button.clicked.connect(slot)
            toolbar.addWidget(button)
        toolbar.addStretch(1)
        root.addLayout(toolbar)
        self.tabs = QTabWidget(self)
        self.tabs.setTabsClosable(True)
        self.tabs.setMovable(True)
        self.tabs.currentChanged.connect(self._tab_changed)
        self.tabs.tabCloseRequested.connect(self._close_tab)
        root.addWidget(self.tabs, 1)
        self.script_status = QLabel(self)
        self.script_status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.script_status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        root.addWidget(self.script_status)

    def _new_tab(self, text: str = "", *, name: str | None = None,
                 modified: bool = False) -> _ScriptTab:
        self._untitled += 1
        tab = _ScriptTab(self, text, name or f"Untitled {self._untitled}.py")
        tab.editor.installEventFilter(self)
        tab.editor.textChanged.connect(self._update_title)
        tab.code_document.modificationChanged.connect(self._update_title)
        index = self.tabs.addTab(tab, tab.name)
        self.tabs.setCurrentIndex(index)
        self._reset_namespace()
        tab.code_document.setModified(modified)
        self._update_title()
        return tab

    def _new_script(self) -> None:
        self._new_tab()

    def _new_minflux_script(self) -> None:
        self._new_tab(_DEFAULT_SCRIPT, modified=True)

    def _tab_changed(self, _index: int) -> None:
        if self.tabs.currentWidget() is None:
            return
        popup = self._completer.popup()
        if popup is not None:
            popup.hide()
        self._completer.setWidget(self.editor)
        self._update_title()

    def handle_local_shortcut(self, sequence: str, event) -> bool:
        """Keep document shortcuts local when the app-wide dispatcher is active."""
        if (event.key() == Qt.Key.Key_Backtab
                and event.modifiers() & Qt.KeyboardModifier.ControlModifier):
            sequence = "Ctrl+Shift+Tab"
        action = self._file_actions.get(sequence)
        if action is None:
            return False
        event.accept()
        if event.type() == QEvent.Type.KeyPress:
            action.trigger()
        return True

    def _discard_placeholder(self) -> None:
        for index in range(self.tabs.count() - 1, -1, -1):
            tab = self._tab_at(index)
            if tab.placeholder and not tab.code_document.isModified():
                self.tabs.removeTab(index)
                tab.deleteLater()

    def _close_current_tab(self) -> None:
        self._close_tab(self.tabs.currentIndex())

    def _next_tab(self) -> None:
        self.tabs.setCurrentIndex((self.tabs.currentIndex() + 1) % self.tabs.count())

    def _previous_tab(self) -> None:
        self.tabs.setCurrentIndex((self.tabs.currentIndex() - 1) % self.tabs.count())

    def _close_tab(self, index: int) -> None:
        if self._running or index < 0:
            return
        tab = self._tab_at(index)
        if not self._confirm_save(tab):
            return
        self.tabs.removeTab(index)
        tab.deleteLater()
        if not self.tabs.count():
            self._new_tab().placeholder = True

    def _confirm_save(self, tab: _ScriptTab) -> bool:
        if not tab.code_document.isModified():
            return True
        self.tabs.setCurrentWidget(tab)
        if self.isMinimized():
            self.showNormal()
        else:
            self.show()
        self.raise_()
        self.activateWindow()
        tab.editor.setFocus()
        choice = QMessageBox.warning(
            self, "Unsaved script", f"Save changes to {tab.path or tab.name}?",
            QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard
            | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Save)
        if choice == QMessageBox.StandardButton.Save:
            return self._save_script()
        return choice == QMessageBox.StandardButton.Discard

    def confirm_close(self) -> bool:
        """Resolve unsaved documents before the application starts shutdown."""
        if self._running:
            return False
        return all(self._confirm_save(self._tab_at(i)) for i in range(self.tabs.count()))

    def _editor_is_dark(self) -> bool:
        """The main window's dark-mode rule, applied to the editor background."""
        return self.editor.palette().color(QPalette.ColorRole.Base).lightness() < 128

    def _sync_highlighter_scheme(self) -> None:
        """Follow a light/dark switch of the editor's background."""
        if self._highlighter is not None:
            self._highlighter.set_dark(self._editor_is_dark())

    def _mono_font(self, size: int) -> QFont:
        font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        font.setStyleHint(QFont.StyleHint.Monospace)
        font.setPointSize(size)
        return font

    def _install_completer(self) -> None:
        self._completion_model = QStringListModel(self)
        self._completer = QCompleter(self._completion_model, self)
        self._completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self._completer.setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
        self._completer.activated[str].connect(self._insert_completion)

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 - Qt API
        if self.tabs.currentWidget() is not None and obj is self.editor and event.type() == QEvent.Type.KeyPress:
            if self._handle_editor_key(event):
                return True
        return super().eventFilter(obj, event)

    def _handle_editor_key(self, event) -> bool:
        popup = self._completer.popup()
        if popup.isVisible() and event.key() in (
            Qt.Key.Key_Enter,
            Qt.Key.Key_Return,
            Qt.Key.Key_Escape,
            Qt.Key.Key_Tab,
            Qt.Key.Key_Backtab,
        ):
            return False

        ctrl_space = (
            event.key() == Qt.Key.Key_Space
            and event.modifiers() & Qt.KeyboardModifier.ControlModifier
        )
        if ctrl_space:
            self._show_completion()
            return True

        if event.text() == ".":
            QTimer.singleShot(0, self._show_completion)
            return False

        if event.text() or event.key() in (Qt.Key.Key_Backspace, Qt.Key.Key_Delete):
            QTimer.singleShot(0, self._maybe_update_completion)
        return False

    def _completion_context(self) -> tuple[str, str] | None:
        cursor = self.editor.textCursor()
        text = self.editor.toPlainText()[:cursor.position()]
        tail = []
        for ch in reversed(text):
            if ch.isalnum() or ch in {"_", "."}:
                tail.append(ch)
            else:
                break
        token = "".join(reversed(tail))
        if "." not in token:
            return None
        obj, prefix = token.rsplit(".", 1)
        obj = obj.strip()
        if obj not in _COMPLETION_MAP:
            return None
        return obj, prefix

    def _maybe_update_completion(self) -> None:
        if self._completer.popup().isVisible():
            self._show_completion()

    def _show_completion(self) -> None:
        context = self._completion_context()
        if context is None:
            self._completer.popup().hide()
            return
        obj, prefix = context
        candidates = [
            item for item in _COMPLETION_MAP[obj]
            if item.lower().startswith(prefix.lower())
        ]
        if not candidates:
            self._completer.popup().hide()
            return
        self._completion_prefix = prefix
        self._completion_model.setStringList(candidates)
        self._completer.setCompletionPrefix(prefix)
        popup = self._completer.popup()
        popup.setCurrentIndex(self._completer.completionModel().index(0, 0))
        rect = self.editor.cursorRect()
        rect.setWidth(max(260, popup.sizeHintForColumn(0) + popup.verticalScrollBar().sizeHint().width()))
        self._completer.complete(rect)

    def _insert_completion(self, completion: str) -> None:
        cursor = self.editor.textCursor()
        for _ in self._completion_prefix:
            cursor.deletePreviousChar()
        cursor.insertText(completion)
        self.editor.setTextCursor(cursor)

    def _reset_namespace(self) -> None:
        mfv_module = install_runtime_module(self._state.mfv)
        self._tab.namespace = {
            "__name__": "__main__",
            "__file__": str(self._path) if self._path else "<script-editor>",
            "mfv": mfv_module,
            "np": np,
            "numpy": np,
        }

    def set_script(self, text: str, *, source_name: str | None = None) -> None:
        """Open generated code in a new unsaved tab, preserving existing work."""
        self._discard_placeholder()
        self._new_tab(str(text), name=source_name, modified=True)

    def _append_output(self, text: str, *, is_err: bool = False) -> None:
        self._output_to(self._tab, text, is_err=is_err)

    def _output_to(self, tab: _ScriptTab, text: str, *, is_err: bool = False) -> None:
        tab.output.moveCursor(QTextCursor.MoveOperation.End)
        tab.output.insertPlainText(text)
        tab.output.verticalScrollBar().setValue(tab.output.verticalScrollBar().maximum())
        ConsoleWindow.write_app_message(text, is_err=is_err, show_on_error=is_err)

    @pyqtSlot(object, str, bool)
    def _show_script_output(self, tab: _ScriptTab, text: str, is_err: bool) -> None:
        """Show a script's output on the GUI thread, from any writer.

        Into its tab's pane while the tab is open. A script can keep its
        stream after the tab has closed (``held = sys.stderr``,
        ``logging.basicConfig()``); that text goes to the Console instead.
        Other threads reach this through :attr:`_thread_output`.
        """
        if any(self._tab_at(index) is tab for index in range(self.tabs.count())):
            self._output_to(tab, text, is_err=is_err)
        else:
            ConsoleWindow.write_app_message(text, is_err=is_err, show_on_error=is_err)

    def _clear_output(self) -> None:
        self.output.clear()

    def _run_all(self) -> None:
        self._execute(self.editor.toPlainText())

    def _run_selection(self) -> None:
        cursor = self.editor.textCursor()
        code = cursor.selectedText().replace("\u2029", "\n")
        if not code.strip():
            code = self.editor.toPlainText()
        self._execute(code, selection=bool(cursor.hasSelection()))

    def _execute(self, code: str, *, selection: bool = False) -> None:
        if self._running or not code.strip():
            return
        tab = self._tab
        tab.placeholder = False
        self._running = True
        install_runtime_module(self._state.mfv)
        filename = str(tab.path or f"<{tab.name}>")
        tab.namespace["__file__"] = filename
        label = f"{'selection in' if selection else 'script'} {filename}"
        self._output_to(tab, f"\n>>> Running script: {filename}\n")
        def append(text: str, *, is_err: bool = False) -> None:
            self._show_script_output(tab, text, is_err)
        def post(text: str, is_err: bool) -> None:
            try:
                self._thread_output.emit(tab, text, is_err)
            except RuntimeError:                # this window is gone (shutdown)
                ConsoleWindow.write_app_message(text, is_err=is_err)
        stdout = _ScriptOutputStream(append, post, is_err=False)
        stderr = _ScriptOutputStream(append, post, is_err=True)
        outcome = "completed"
        recorder = self._state.recorder
        replay = script_marker(tab.editor.toPlainText()) == MACRO_MARKER
        resume_recording = replay and recorder.enabled
        if resume_recording:
            recorder.stop()
        try:
            suppression = self._state.mfv.calls.suppress() if replay else contextlib.nullcontext()
            with suppression, contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                exec(compile(code, filename, "exec"), tab.namespace)
        except SystemExit as exc:
            # `sys.exit()` / `raise SystemExit` is the documented way for a
            # script to stop itself early -- a cancelled parameter dialog is the
            # usual reason. It is not a failure, so it must not be reported as a
            # traceback: that reads as a crash for something the user asked for.
            outcome = "failed" if _is_failure_exit(exc) else "stopped"
            append(_stopped_message(exc), is_err=_is_failure_exit(exc))
        except KeyboardInterrupt:
            outcome = "interrupted"
            append(">>> Interrupted\n", is_err=False)
        except BaseException:
            outcome = "failed"
            append(traceback.format_exc(), is_err=True)
        else:
            append(">>> Done\n")
        finally:
            self._running = False
            if resume_recording:
                recorder.start(clear=False)
            self._state.log(f"Python {label}: {outcome}.", "ERROR" if outcome == "failed" else "INFO")

    def _open_script(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Open Python script",
            str(self._path.parent if self._path else _project_scripts_directory()),
            "Python scripts (*.py);;All files (*)",
        )
        for path in paths:
            self._open_recent_script(path)

    def _open_recent_script(self, path: str) -> None:
        try:
            self.open_script_file(path)
        except (OSError, SyntaxError, UnicodeDecodeError) as exc:
            QMessageBox.critical(self, "Open script", f"Could not open script:\n{exc}")

    def open_script_file(self, path) -> None:
        """Load *path* into the editor as text. It is never run.

        Opening is reading, nothing more: a script with a syntax error, or one
        that would fail, opens like any other. The encoding is Python's own
        rule for source files -- a PEP 263 declaration or a UTF-8 BOM, else
        UTF-8 -- so a script that declares another encoding reads correctly.
        Raises ``OSError``, ``SyntaxError`` (an invalid encoding declaration)
        or ``UnicodeDecodeError``; the editor is left unchanged on failure.
        A path already open selects its tab without reloading unsaved edits.
        """
        source = Path(os.path.abspath(path))
        for index in range(self.tabs.count()):
            tab = self._tab_at(index)
            if tab.path == source:
                self.tabs.setCurrentWidget(tab)
                self._state.record_recent_file(str(source))
                return
        text, encoding = read_script(source)
        self._discard_placeholder()
        tab = self._new_tab(text)
        tab.path, tab.encoding = source, encoding
        self._update_title()
        self._reset_namespace()
        self._state.record_recent_file(str(source))
        self._state.log(f"Opened script '{source.name}' in the Script Editor (not run).", "INFO")

    def _save_script(self) -> bool:
        if self._path is None:
            return self._save_script_as()
        return self._write_script(self._path)

    def _save_script_as(self) -> bool:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Python script",
            str(self._path if self._path else Path.home() / "minflux_script.py"),
            "Python scripts (*.py);;All files (*)",
        )
        if not path:
            return False
        target = Path(path)
        if not target.suffix:
            target = target.with_suffix(".py")
        return self._write_script(target)

    def _write_script(self, path: Path) -> bool:
        target = Path(os.path.abspath(path))
        for index in range(self.tabs.count()):
            tab = self._tab_at(index)
            if tab is not self._tab and tab.path == target:
                QMessageBox.warning(self, "Save script", "That file is already open in another tab.")
                return False
        try:
            encoding = write_script(target, self.editor.toPlainText(), encoding=self._encoding)
        except (OSError, UnicodeError, SyntaxError, LookupError) as exc:
            QMessageBox.critical(self, "Save script", f"Could not save script:\n{exc}")
            return False
        self._tab.path, self._tab.encoding = target, encoding
        self._tab.placeholder = False
        self._tab.code_document.setModified(False)
        self._update_title()
        self._state.record_recent_file(str(target))
        self._state.log(f"Saved script: {target}", "INFO")
        self._append_output(f"Saved script: {target}\n")
        return True

    def _update_title(self) -> None:
        for index in range(self.tabs.count()):
            tab = self._tab_at(index)
            name = tab.path.name if tab.path else tab.name
            dirty = " *" if tab.code_document.isModified() else ""
            self.tabs.setTabText(index, name + dirty)
            self.tabs.setTabToolTip(index, str(tab.path or tab.name))
        if self.tabs.currentWidget() is None:
            return
        name = self.tabs.tabText(self.tabs.currentIndex())
        self.setWindowTitle(f"Script Editor - {name}")
        self.script_status.setText(f"{script_kind(self.editor.toPlainText())} · "
                                   f"Viewer Python · {self._path or 'Not saved'}")
        self.script_status.setToolTip(
            "Script type is inferred from a header or API references; it is not a compatibility check. "
            "Every tab runs in the viewer's Python environment. Modules and viewer state are shared.")

    def _populate_recent_scripts(self) -> None:
        self.recent_menu.clear()
        prefs = self._state.prefs.get("file", {})
        limit = max(1, int(prefs.get("num_file_history", 5) or 5))
        paths = [path for path in prefs.get("recent_files", [])
                 if isinstance(path, str) and Path(path).suffix.lower() == ".py"][:limit]
        for path in paths:
            action = QAction(path.replace("&", "&&"), self.recent_menu)
            self.recent_menu.addAction(action)
            action.setData(path)
            action.triggered.connect(lambda _checked=False, p=path: self._open_recent_script(p))
        if not paths:
            action = QAction("(none)", self.recent_menu)
            action.setEnabled(False)
            self.recent_menu.addAction(action)

    def _process_folder_template(self) -> None:
        path = _project_scripts_directory() / "process_folder_template.py"
        try:
            text, _encoding = read_script(path)
        except (OSError, SyntaxError, UnicodeError) as exc:
            QMessageBox.warning(self, "Process Folder", f"Could not read the template:\n{exc}")
            return
        self.set_script(text, source_name="Process Folder.py")

    def _show_recorder(self) -> None:
        if self._parent_window is not None:
            self._parent_window.show_macro_recorder()

    def _show_environment_help(self) -> None:
        import sys

        self._show_text_help("Python Packages / Environments", (
            f"Python {sys.version}\nRuntime: {sys.executable}\n\n"
            "All tabs use this Python runtime. Each tab has its own variables; imported "
            "modules and the live viewer are shared.\n\n"
            "Add compatible packages (including Matplotlib) in Preferences > Plugin > "
            "Python packages. Install required dependencies explicitly. Existing site-packages "
            "folders must match this Python/platform. They extend this runtime, not switch it.\n\n"
            "For plots saved to disk, select Matplotlib's Agg backend before importing pyplot. "
            "Interactive plotting must use PyQt6 in the viewer's GUI thread.\n\n"
            "A different venv/interpreter needs a separate process. It cannot access the live "
            "mfv session. Exchange saved data/results; standalone minflux_viewer.api.io works "
            "when the viewer package is installed in that environment.\n\n"
            "For multiple source files, folder plugins with plugin.toml and relative imports "
            "are supported. Editor tabs do not reload helper modules or change the process's "
            "working directory. Use pathlib.Path(__file__).parent for paths beside a saved script."
        ))

    def _show_api_help(self) -> None:
        self._show_text_help("Script Editor API Help", _API_HELP)

    def _show_text_help(self, title: str, content: str) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle(title)
        dialog.resize(760, 560)
        layout = QVBoxLayout(dialog)
        text = QPlainTextEdit(dialog)
        text.setReadOnly(True)
        text.setFont(self._mono_font(10))
        text.setPlainText(content)
        layout.addWidget(text)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, dialog)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        dialog.exec()

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        if self._force_close:
            event.accept()
            return
        self.hide()
        event.ignore()

    def force_close(self) -> None:
        """Allow the main application shutdown path to really close the editor."""
        self._force_close = True
        self.close()
