"""Document ownership, persistence and recorder handoff through the editor."""

from pathlib import Path

import pytest
from PyQt6.QtWidgets import QMessageBox

from minflux_viewer.core.app_state import AppState
from minflux_viewer.ui.tools.script_editor_window import ScriptEditorWindow


@pytest.fixture
def editor(qtbot):
    state = AppState()
    state.prefs["file"]["recent_files"] = []
    window = ScriptEditorWindow(state)
    qtbot.addWidget(window)
    yield window
    window.force_close()


def test_documents_keep_text_globals_output_and_unsaved_edits(editor, tmp_path):
    first, second = tmp_path / "first.py", tmp_path / "second.py"
    first.write_text("value = 17\nprint(value)\n", encoding="utf-8")
    second.write_text("print('second')\n", encoding="utf-8")
    editor.open_script_file(first)
    one = editor._tab
    editor._run_all()
    editor.editor.insertPlainText("# edited\n")
    edited = editor.editor.toPlainText()
    editor.open_script_file(second)
    two = editor._tab
    editor._run_all()
    assert "value" not in two.namespace
    assert "17" in one.output.toPlainText().splitlines()
    assert "17" not in two.output.toPlainText().splitlines()
    editor.open_script_file(first.parent / "." / first.name)
    assert editor.tabs.count() == 2
    assert editor._tab is one
    assert editor.editor.toPlainText() == edited
    assert editor._namespace["value"] == 17
    assert editor.editor.document().isModified()
    assert "*" in editor.windowTitle()
    assert editor._state.prefs["file"]["recent_files"] == [str(first), str(second)]


def test_saved_starter_document_is_preserved_when_opening_another(editor, tmp_path):
    first, second = tmp_path / "saved_example.py", tmp_path / "other.py"
    assert editor._write_script(first)
    second.write_text("pass", encoding="utf-8")
    editor.open_script_file(second)
    assert editor.tabs.count() == 2
    assert editor.tabs.widget(0).path == first


def test_running_starter_document_preserves_its_variables_and_output(editor):
    starter = editor._tab
    editor._execute("answer = 42\nprint(answer)")
    editor.set_script("pass", source_name="Next")
    assert editor.tabs.count() == 2
    assert starter.namespace["answer"] == 42
    assert "42" in starter.output.toPlainText()


def test_save_as_failure_retains_original_identity_and_dirty_flag(editor, tmp_path, monkeypatch):
    original = tmp_path / "old.py"
    original.write_text("old = 1", encoding="utf-8")
    editor.open_script_file(original)
    editor.editor.insertPlainText("# edit\n")
    monkeypatch.setattr(QMessageBox, "critical", lambda *a: None)
    assert not editor._write_script(tmp_path / "missing" / "new.py")
    assert editor._path == original
    assert editor.editor.document().isModified()
    assert original.read_text() == "old = 1"
    assert editor._state.prefs["file"]["recent_files"] == [str(original)]


def test_save_adds_history_and_close_cancel_keeps_document(editor, tmp_path, monkeypatch):
    editor.set_script("print('saved')", source_name="Generated")
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: QMessageBox.StandardButton.Cancel)
    editor._close_current_tab()
    assert editor.tabs.count() == 1
    assert not editor.confirm_close()
    target = tmp_path / "saved.py"
    assert editor._write_script(target)
    assert editor.confirm_close()
    editor._populate_recent_scripts()
    assert editor.recent_menu.actions()[0].data() == str(target)
    editor._close_current_tab()
    editor.recent_menu.actions()[0].trigger()
    assert editor.editor.toPlainText() == "print('saved')"
    assert not editor.editor.document().isModified()


def test_completed_save_clears_dirty_flag_even_when_stage_removal_is_denied(editor, tmp_path, monkeypatch):
    import os

    target = tmp_path / "saved.py"
    editor.set_script("saved = True")
    shown = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *a: shown.append(a))
    rmdir = os.rmdir

    def deny_stage(path, *args, **kwargs):
        if Path(path).name.startswith(".saved.py."):
            raise PermissionError("stage removal denied")
        return rmdir(path, *args, **kwargs)

    monkeypatch.setattr(os, "rmdir", deny_stage)
    assert editor._write_script(target)
    assert target.read_text(encoding="utf-8") == "saved = True"
    assert not editor.editor.document().isModified()
    assert editor._path == target
    assert editor._state.prefs["file"]["recent_files"][0] == str(target)
    assert not shown


def test_generated_scripts_preserve_work_and_are_minflux_python(editor):
    editor.editor.insertPlainText("# important\n")
    previous = editor._tab
    editor._process_folder_template()
    assert editor.tabs.count() == 2
    assert "important" in previous.editor.toPlainText()
    assert "def process_one(" in editor.editor.toPlainText()
    assert editor._path is None
    assert editor.editor.document().isModified()
    assert "MINFLUX Viewer Python" in editor.script_status.text()


def test_generic_main_guard_runs_and_history_records_outcome(editor):
    editor.set_script("if __name__ == '__main__':\n    print('main ran')\n", source_name="generic.py")
    editor._run_all()
    assert "main ran" in editor.output.toPlainText()
    assert "Generic Python" in editor.script_status.text()
    assert "generic.py" in editor._state.log_history[-1]["message"]
    assert "completed" in editor._state.log_history[-1]["message"]


def test_saving_over_another_open_document_is_refused(editor, tmp_path, monkeypatch):
    path = tmp_path / "first.py"
    path.write_text("original", encoding="utf-8")
    editor.open_script_file(path)
    editor.set_script("replacement")
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: QMessageBox.StandardButton.Ok)
    assert not editor._write_script(path)
    assert path.read_text() == "original"
    assert editor._path is None


def test_replaying_macro_does_not_extend_live_recording(editor):
    recorder = editor._state.recorder
    recorder.start()
    recorder.append("Message", code="mfv.ui.log('replayed')", gui_class="gui_free")
    editor.set_script(recorder.script(), source_name="Recorded Macro")
    before = recorder.steps()
    editor._run_all()
    assert recorder.enabled
    assert recorder.steps() == before
    assert "Done" in editor.output.toPlainText()


def test_quit_cancellation_precedes_main_window_shutdown(qtbot, monkeypatch):
    from minflux_viewer.ui.main_window import MainWindow

    window = MainWindow(AppState())
    qtbot.addWidget(window)
    editor = window.show_script_editor()
    editor.set_script("unsaved = True")
    editor.hide()

    def cancel(*args):
        assert editor.isVisible(), "Show the hidden script before asking what to save"
        assert editor.editor.toPlainText() == "unsaved = True"
        return QMessageBox.StandardButton.Cancel

    monkeypatch.setattr(QMessageBox, "warning", cancel)
    assert not window.close()
    assert not window._is_shutting_down
    assert editor.editor.toPlainText() == "unsaved = True"
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: QMessageBox.StandardButton.Discard)
    assert window.close()


def test_recent_script_appears_in_main_history(qtbot, tmp_path):
    from minflux_viewer.ui.main_window import MainWindow

    state = AppState()
    state.prefs["file"]["recent_files"] = []
    window = MainWindow(state)
    qtbot.addWidget(window)
    path = tmp_path / "history.py"
    path.write_text("pass", encoding="utf-8")
    window.show_script_editor().open_script_file(path)
    window._refresh_recent_menu_if_stale()
    assert Path(window._recent_menu.actions()[0].data()) == path
    window.close()


def test_control_save_in_editor_saves_script_instead_of_dataset(qtbot, tmp_path):
    from PyQt6.QtCore import Qt
    from PyQt6.QtGui import QAction
    from PyQt6.QtTest import QTest

    from minflux_viewer.ui.main_window import MainWindow

    state = AppState()
    window = MainWindow(state)
    qtbot.addWidget(window)
    editor = window.show_script_editor()
    target = tmp_path / "saved.py"
    target.write_text("pass", encoding="utf-8")
    editor.open_script_file(target)
    editor.editor.insertPlainText("# edit\n")
    dataset_saves = []
    action = QAction("Save Dataset", window)
    action.triggered.connect(lambda: dataset_saves.append(True))
    window._shortcut_actions["save"] = action
    editor.activateWindow()
    editor.editor.setFocus()
    QTest.keyClick(editor.editor, Qt.Key.Key_S, Qt.KeyboardModifier.ControlModifier)
    assert target.read_text() == "# edit\npass"
    assert not editor.editor.document().isModified()
    assert dataset_saves == []
    window.close()


def test_control_tab_cycles_editor_tabs_without_switching_datasets(qtbot):
    from PyQt6.QtCore import Qt
    from PyQt6.QtGui import QAction
    from PyQt6.QtTest import QTest

    from minflux_viewer.ui.main_window import MainWindow

    window = MainWindow(AppState())
    qtbot.addWidget(window)
    editor = window.show_script_editor()
    first = editor._tab
    editor._new_script()
    second = editor._tab
    dataset_switches = []
    for key in ("next_dataset", "previous_dataset"):
        action = QAction(key, window)
        action.triggered.connect(lambda: dataset_switches.append(True))
        window._shortcut_actions[key] = action
    editor.activateWindow()
    editor.editor.setFocus()
    QTest.keyClick(editor.editor, Qt.Key.Key_Tab, Qt.KeyboardModifier.ControlModifier)
    assert editor._tab is first
    QTest.keyClick(editor.editor, Qt.Key.Key_Tab,
                   Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier)
    assert editor._tab is second
    QTest.keyClick(editor.editor, Qt.Key.Key_Backtab,
                   Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier)
    assert editor._tab is first
    assert dataset_switches == []
    window.close()


def test_open_and_save_preserve_user_path_spelling_without_resolution(editor, tmp_path, monkeypatch):
    path = tmp_path / "spelled.py"
    path.write_text("pass", encoding="utf-8")
    monkeypatch.setattr(Path, "resolve", lambda *a, **k: pytest.fail("Resolved script path"))
    editor.open_script_file(path)
    assert editor._path == path
    assert editor._write_script(path)
    assert editor._state.prefs["file"]["recent_files"][0] == str(path)
