"""Output that other threads write while a script runs reaches the Script
Editor through the GUI thread only.

While a script runs, its output pane is ``sys.stdout`` and ``sys.stderr`` for
the whole process, so a background task, a warning shown from one, or a plain
thread writes to it as well. Qt widgets may only be touched from the GUI thread.
"""

import threading

import pytest
from PyQt6 import sip
from PyQt6.QtCore import QCoreApplication, QEvent

from minflux_viewer.core.app_state import AppState
from minflux_viewer.ui.tools import script_editor_window as module
from minflux_viewer.ui.tools.script_editor_window import ScriptEditorWindow


@pytest.fixture
def editor(qtbot):
    state = AppState()
    state.prefs["file"]["recent_files"] = []
    window = ScriptEditorWindow(state)
    qtbot.addWidget(window)
    yield window
    window.force_close()


@pytest.fixture
def pane_writers(editor, monkeypatch):
    """Identities of the threads that wrote into an output pane."""
    writers: list[int] = []
    real = editor._output_to

    def spy(tab, text, *, is_err=False):
        writers.append(threading.get_ident())
        real(tab, text, is_err=is_err)
    monkeypatch.setattr(editor, "_output_to", spy)
    return writers


WORKER_SCRIPT = (
    "import sys, threading\n"
    "def work():\n"
    "    print('worker out')\n"
    "    sys.stderr.write('worker err\\n')\n"
    "worker = threading.Thread(target=work)\n"
    "worker.start()\n"
    "worker.join(30)\n"
    "print('script out')\n"
)


def test_a_worker_writing_while_the_script_runs_is_shown_by_the_gui_thread(
        editor, pane_writers, qtbot):
    editor._execute(WORKER_SCRIPT)
    out = editor.output.toPlainText()
    assert "script out" in out and ">>> Done" in out
    # Queued while the GUI thread was busy running the script; shown after.
    qtbot.waitUntil(lambda: "worker err" in editor.output.toPlainText(), timeout=5000)
    assert "worker out" in editor.output.toPlainText()
    assert set(pane_writers) == {threading.get_ident()}


def test_the_scripts_own_output_is_still_shown_at_once(editor, pane_writers):
    editor._execute("print('first')\nimport sys\nsys.stderr.write('second\\n')")
    out = editor.output.toPlainText()
    assert out.index("first") < out.index("second") < out.index(">>> Done")
    assert set(pane_writers) == {threading.get_ident()}


@pytest.fixture
def console(monkeypatch):
    """What reaches the Console instead of a pane."""
    seen: list[str] = []
    monkeypatch.setattr(module.ConsoleWindow, "write_app_message",
                        lambda text, **_kwargs: seen.append(text))
    return seen


def _close(editor, tab):
    """Close *tab* and delete its widgets, keeping another tab open."""
    editor._new_tab("print('kept')")
    editor.tabs.removeTab(editor.tabs.indexOf(tab))
    tab.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
    assert sip.isdeleted(tab)


def _write_from_a_worker(stream, text) -> list[BaseException]:
    errors: list[BaseException] = []

    def work():
        try:
            stream.write(text)
        except BaseException as exc:                 # reported by the assertion
            errors.append(exc)
    worker = threading.Thread(target=work)
    worker.start()
    worker.join(10)
    return errors


def test_text_for_a_closed_tab_still_reaches_the_console(editor, qtbot, console):
    closed = editor._tab
    _close(editor, closed)
    worker = threading.Thread(target=lambda: editor._thread_output.emit(closed, "late\n", False))
    worker.start()
    worker.join(10)
    qtbot.waitUntil(lambda: "late\n" in console, timeout=5000)
    assert "late" not in editor.output.toPlainText()


def test_a_stream_kept_after_its_tab_closed_writes_to_the_console(editor, qtbot, console):
    """A script can keep its stream (``held = sys.stderr``,
    ``logging.basicConfig()``); writing to it later, from the GUI thread or a
    worker, must reach the Console, not a deleted pane."""
    closed = editor._tab
    editor._execute("import sys\nheld = sys.stderr")
    held = closed.namespace["held"]
    _close(editor, closed)
    held.write("from the GUI thread\n")
    assert _write_from_a_worker(held, "from a worker\n") == []
    qtbot.waitUntil(lambda: "from a worker\n" in console, timeout=5000)
    assert "from the GUI thread\n" in console


def test_a_worker_writing_after_the_window_is_gone_does_not_fail(qtbot, console):
    window = ScriptEditorWindow(AppState())
    window._execute("import sys\nheld = sys.stdout")
    held = window._tab.namespace["held"]
    sip.delete(window)
    assert _write_from_a_worker(held, "after shutdown\n") == []
    assert "after shutdown\n" in console
