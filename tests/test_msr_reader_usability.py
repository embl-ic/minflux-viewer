"""File numbering, input affordances and consistent Reader inspection outcomes."""
from __future__ import annotations

from pathlib import Path

import pytest
from PyQt6.QtWidgets import QApplication, QMenu, QMessageBox, QPushButton

from minflux_viewer.msr.entry_identity import dataset_items
from tests import test_msr_workspace as fixtures

acquisition_file = fixtures.acquisition_file
workspace = fixtures.workspace


def test_source_numbers_and_folder_ranges_follow_display_order_without_parsing(workspace, tmp_path, qtbot, monkeypatch):
    dialog, state = workspace
    initial = Path(dialog._current_path)
    before = dialog._current_path
    monkeypatch.setattr(dialog, "_start_parse_worker", lambda *_: pytest.fail("Input management must not parse"))
    standalone = tmp_path / "standalone.msr"
    later = tmp_path / "later.msr"
    standalone.write_bytes(initial.read_bytes())
    later.write_bytes(initial.read_bytes())
    folder = tmp_path / "batch"
    (folder / "sub").mkdir(parents=True)
    children = [folder / "a.msr", folder / "b.msr", folder / "sub" / "c.msr"]
    for path in children:
        path.write_bytes(initial.read_bytes())
    dialog.add_paths([standalone, folder, later])
    qtbot.waitUntil(lambda: all(str(path) in dialog._sources for path in children), timeout=10000)
    assert dialog.sources_tree.header().visualIndex(1) == 0
    assert dialog._sources[str(initial)].text(1) == "1"
    assert dialog._sources[str(standalone)].text(1) == "2"
    group = dialog._folders[str(folder)]
    assert group.text(1) == "3–5"
    group.setExpanded(False)
    assert group.text(1) == "3–5"
    assert dialog._sources[str(later)].text(1) == "6"
    dialog.sources_tree.clearSelection()
    dialog._sources[str(children[0])].setSelected(True)
    dialog._remove_sources()
    assert group.text(1) == "3–4" and dialog._sources[str(later)].text(1) == "5"
    assert dialog._current_path == before and not state.datasets
    assert all(path.exists() for path in children)


def test_parsed_indices_follow_duplicate_move_remove_and_locations_deduplicate(workspace, monkeypatch):
    dialog, _state = workspace
    original = dialog.tree.topLevelItem(0)
    dialog.tree.clearSelection()
    original.setSelected(True)
    dialog._duplicate_parsed_roots()
    duplicate = dialog.tree.topLevelItem(1)
    assert dialog.tree.header().visualIndex(4) == 0
    assert [dialog.tree.topLevelItem(i).text(4) for i in range(2)] == ["1", "2"]
    assert original.child(0).text(4) == ""
    dialog._move_parsed_roots("top")
    assert dialog.tree.topLevelItem(0) is duplicate
    assert duplicate.text(4) == "1" and original.text(4) == "2"
    original.setSelected(True)
    opened = []
    monkeypatch.setattr("minflux_viewer.ui.common.file_manager.reveal_in_file_manager", opened.append)
    menu = QMenu(dialog)
    actions = dialog._root_management_actions(menu, duplicate)
    next(callback for action, callback in actions.items() if action.text() == "Open file location")()
    assert opened == [Path(dialog._current_path)]
    dialog.tree.clearSelection()
    duplicate.setSelected(True)
    dialog._remove_parsed_roots()
    assert dialog.tree.topLevelItemCount() == 1 and original.text(4) == "1"


def test_one_add_button_preserves_both_multi_select_pickers(workspace, monkeypatch):
    dialog, _state = workspace
    calls = []
    monkeypatch.setattr(dialog, "_browse_files", lambda: calls.append("files"))
    monkeypatch.setattr(dialog, "_browse_folder", lambda: calls.append("folders"))
    buttons = [button for button in dialog.findChildren(QPushButton) if button.text() == "Add files / folders"]
    assert len(buttons) == 1
    actions = buttons[0].menu().actions()
    for action in actions:
        action.trigger()
    assert calls == ["files", "folders"]


@pytest.mark.parametrize("kind", ["acquisition sequence", "mbm info", "image series"])
def test_missing_inspection_info_uses_one_notice_warning_and_beep(workspace, monkeypatch, qtbot, kind):
    dialog, state = workspace
    notes, warnings, beeps = [], [], []
    monkeypatch.setattr(state, "log", lambda message, level="INFO", **_kw: notes.append((message, level)))
    monkeypatch.setattr(QMessageBox, "warning", lambda _parent, _title, message: warnings.append(message))
    monkeypatch.setattr(QApplication, "beep", lambda: beeps.append(True))
    if kind == "acquisition sequence":
        monkeypatch.setattr("minflux_viewer.plugins.msr_reader.workspace.native_metadata", lambda _: {})
        dialog._view_sequence()
    elif kind == "mbm info":
        dataset_items(dialog.parsed)[0][1]["_mbm"] = None
        dialog._view_mbm()
        qtbot.waitUntil(lambda: dialog._preview_task is None, timeout=10000)
    else:
        monkeypatch.setattr(dialog, "_gather_image_series_for_dialog", lambda **_kwargs: [])
        monkeypatch.setattr(dialog, "_open_obf_series_group", lambda *_a, **_kw: False)
        dialog._view_images()
    assert len(warnings) == len(beeps) == 1
    assert warnings == [dialog._status.text()]
    assert notes == [(warnings[0].split("] ", 1)[1], "INFO")]
    assert warnings[0].startswith(f"[INFO] No {kind} available:")
    assert not any("Preparing MBM" in note for note, _level in notes)


def test_mbm_success_has_a_result_notice_without_preparing_log(workspace, monkeypatch, qtbot):
    dialog, state = workspace
    notes = []
    monkeypatch.setattr(state, "log", lambda message, level="INFO", **_kw: notes.append((message, level)))
    monkeypatch.setattr(QMessageBox, "warning", lambda *_args: pytest.fail("MBM exists"))
    dialog._view_mbm()
    qtbot.waitUntil(lambda: dialog._preview_task is None, timeout=10000)
    assert notes == [(dialog._status.text().split("] ", 1)[1], "INFO")]
    assert dialog._status.text().startswith("[INFO] View mbm info...:")


def test_mbm_read_failure_uses_the_same_notice_channels(workspace, monkeypatch, qtbot):
    dialog, state = workspace
    notes, warnings, beeps = [], [], []
    monkeypatch.setattr(state, "log", lambda message, level="INFO", **_kw: notes.append((message, level)))
    monkeypatch.setattr(QMessageBox, "warning", lambda _parent, _title, message: warnings.append(message))
    monkeypatch.setattr(QApplication, "beep", lambda: beeps.append(True))

    def fail(*_args, **_kwargs):
        raise ValueError("Cannot read localization bounds")

    monkeypatch.setattr("minflux_viewer.msr.acquisition.localization_bounds", fail)
    dialog._view_mbm()
    qtbot.waitUntil(lambda: dialog._preview_task is None, timeout=10000)
    assert len(warnings) == len(beeps) == 1
    assert warnings == [dialog._status.text()]
    assert notes == [(warnings[0].split("] ", 1)[1], "ERROR")]
    assert "[ERROR] View mbm info...:" in warnings[0] and "Cannot read" in warnings[0]
