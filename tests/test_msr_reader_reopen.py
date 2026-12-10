"""Reader admission choices publish corrected data without silently discarding it."""
import copy

import pytest
from PyQt6.QtWidgets import QMessageBox

from minflux_viewer.msr.acquisition import build_datasets
from minflux_viewer.ui.common.msr_reopen import resolve_reader_reopens
from tests import test_msr_workspace as fixtures

acquisition_file = fixtures.acquisition_file
workspace = fixtures.workspace


@pytest.mark.parametrize("choice", ["Update existing", "Open separate copy", "Cancel"])
def test_reopen_choice_is_explicit_and_preserves_or_retires_identity(workspace, monkeypatch, choice):
    dialog, state = workspace
    original = build_datasets(dialog.parsed, dialog._current_path, prefs=state.prefs)[0]
    state.add_dataset(original)
    key = state.key_of(original)
    candidate = build_datasets(dialog.parsed, dialog._current_path, prefs=state.prefs)[0]
    candidate.metadata["msr_drift_correction"] = {"gris": [12]}
    source_path = candidate.metadata["msr_source_path"]
    seen = []

    def choose(box):
        assert "filters" in box.informativeText()
        seen.append(True)
        button = next(button for button in box.buttons() if button.text().replace("&", "") == choice)
        monkeypatch.setattr(box, "clickedButton", lambda: button)

    monkeypatch.setattr(QMessageBox, "exec", choose)
    accepted = resolve_reader_reopens(state, None, dialog, [candidate])
    assert seen == [True]
    if choice == "Cancel":
        assert not accepted and state.datasets == [original]
        assert state.key_of(original) == key
    else:
        assert accepted
        index = state.add_dataset(candidate)
        assert state.datasets[index] is candidate
        assert candidate.metadata["msr_source_path"] == source_path
        if choice == "Update existing":
            assert state.key_of(original) is None and len(state.datasets) == 1
        else:
            assert state.key_of(original) == key and len(state.datasets) == 2
            assert candidate.file.path != original.file.path
            assert candidate.metadata["reader_copy_of"] == original.file.path


def test_unchanged_reopen_keeps_normal_reuse_without_prompt(workspace, monkeypatch):
    dialog, state = workspace
    original = build_datasets(dialog.parsed, dialog._current_path, prefs=state.prefs)[0]
    state.add_dataset(original)
    same = copy.deepcopy(original)
    monkeypatch.setattr(QMessageBox, "exec", lambda *_args: pytest.fail("No processing difference"))
    assert resolve_reader_reopens(state, None, dialog, [same])
    assert state.add_dataset(same) == 0 and state.datasets[0] is original


def test_reopen_question_identifies_changes_and_total_scope(workspace, monkeypatch):
    dialog, state = workspace
    original = build_datasets(dialog.parsed, dialog._current_path, prefs=state.prefs)[0]
    original.file.name = "changed channel"
    unchanged = copy.deepcopy(original)
    unchanged.file.name = "unchanged channel"
    state.add_dataset(original)
    state.add_dataset(unchanged)
    candidate = copy.deepcopy(original)
    candidate.metadata["msr_drift_correction"] = {"gris": [12]}
    candidate.metadata["confocal_signal_mappings"] = [{"attribute": "confocal"}]
    candidate.state["overlay_transform"] = {"matrix": [1, 0, 0, 1]}

    def cancel(box):
        assert "changed channel" in box.text() and "unchanged channel" not in box.text()
        assert all(reason in box.text() for reason in ("drift correction", "beads [12]", "confocal mapping", "channel registration"))
        assert "all 2 matching" in box.informativeText()
        assert "unchanged channel" in box.detailedText()
        monkeypatch.setattr(box, "clickedButton", lambda: None)

    monkeypatch.setattr(QMessageBox, "exec", cancel)
    assert not resolve_reader_reopens(state, None, dialog, [candidate, copy.deepcopy(unchanged)])
    assert state.datasets == [original, unchanged]


def test_update_retires_main_window_views_and_installs_new_coordinates(workspace, qtbot, monkeypatch):
    import numpy as np
    from PyQt6.QtWidgets import QDialog

    from minflux_viewer.ui.common.qt_lifecycle import qobject_alive
    from minflux_viewer.ui.main_window import MainWindow

    dialog, state = workspace
    owner = MainWindow(state)
    qtbot.addWidget(owner)
    original = build_datasets(dialog.parsed, dialog._current_path, prefs=state.prefs)[0]
    state.add_dataset(original)
    old_key = state.key_of(original)
    old_view = QDialog()
    qtbot.addWidget(old_view)
    old_view.show()
    owner._data_windows[0] = old_view
    dialog._owner = owner
    candidate = build_datasets(dialog.parsed, dialog._current_path, prefs=state.prefs)[0]
    expected = candidate.attr["loc_x"] + 2e-8
    candidate.attr.replace_coordinates(loc_x=expected)
    candidate.metadata["msr_drift_correction"] = {"gris": [12]}

    def update(box):
        button = next(button for button in box.buttons() if button.text() == "Update existing")
        monkeypatch.setattr(box, "clickedButton", lambda: button)

    monkeypatch.setattr(QMessageBox, "exec", update)
    dialog._deliver_plain_open(([candidate], []), dialog.parsed, dialog._current_path)
    assert state.dataset_for(old_key) is None
    assert not qobject_alive(old_view) or not old_view.isVisible()
    assert state.datasets[0] is candidate
    np.testing.assert_array_equal(state.datasets[0].attr["loc_x"], expected)
    dialog._owner = None
    owner.close()
