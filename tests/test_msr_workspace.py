"""The MSR workspace keeps preview, complete opening and export independent."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QMessageBox, QPushButton, QTreeWidgetItem

from minflux_viewer.core.app_state import AppState
from minflux_viewer.msr.entry_identity import dataset_items
from minflux_viewer.msr.mbm_drift import apply_correction
from minflux_viewer.msr.msr_parser import parse_general
from minflux_viewer.plugins.msr_reader.workspace import MsrWorkspaceDialog
from tests import test_msr_conversion as fixtures

acquisition_file = fixtures.acquisition_file


@pytest.fixture
def workspace(qtbot, acquisition_file, tmp_path, monkeypatch):
    monkeypatch.setattr(MsrWorkspaceDialog, "_settings_path", lambda self: tmp_path / "settings.json")
    monkeypatch.setattr(QMessageBox, "question", lambda *_a, **_kw: QMessageBox.StandardButton.Discard)
    state = AppState()
    state.prefs["data"].update(compute_local_density=False, compute_loc_prec=False,
                               show_render=False, show_data_info=False)
    parsed = parse_general(str(acquisition_file), str(tmp_path), log=lambda _line: None)
    dialog = MsrWorkspaceDialog(state, str(acquisition_file), parsed=parsed)
    qtbot.addWidget(dialog)
    yield dialog, state
    dialog._source_state.clear()
    for _key, entry in dataset_items(dialog.parsed):
        entry.pop("drift_correction", None)
    dialog.close()


def test_plain_open_ignores_export_fields_and_does_not_close_workspace(workspace, qtbot):
    dialog, state = workspace
    key, _entry = dataset_items(dialog.parsed)[0]
    dialog.field_selection = {key: {"checked": False, "mfx": [], "mbm": []}}
    dialog.image_field_selection = set()
    dialog._on_open_in_viewer()
    qtbot.waitUntil(lambda: dialog._viewer_open_task is None, timeout=30000)
    assert len(state.datasets) == 1
    assert "eco" in state.datasets[0].mfx_raw
    assert state.datasets[0].metadata["mbm_used"] == ["R113", "R200"]
    assert state.datasets[0].state.get("overlay_id") is None
    assert dialog.parsed and dialog._current_path


def test_export_job_defaults_include_sequences_images_and_native_metadata(workspace):
    dialog, state = workspace
    dialog.out_dir_edit.setText(str(__import__("pathlib").Path(dialog._current_path).parent.parent / "out"))
    job = dialog._job()
    assert set(job.to_config()["components"]) == {"mfx", "mbm", "images", "sequences", "metadata", "search"}
    assert state.datasets == []
    assert dialog.recursive_check.parent() is dialog.tasks.widget(1)


def test_export_scopes_use_side_pane_selection_without_include_ticks(workspace, acquisition_file):
    dialog, _state = workspace
    second = acquisition_file.parent / "second.msr"
    second.write_bytes(acquisition_file.read_bytes())
    dialog.add_paths([second])
    dialog.sources_tree.clearSelection()
    dialog._sources[str(second)].setSelected(True)
    dialog.export_scope.setCurrentIndex(1)
    assert dialog._export_paths() == [str(second)]
    assert dialog._current_path == str(acquisition_file)
    dialog.export_scope.setCurrentIndex(2)
    assert set(dialog._export_paths()) == {str(second), str(acquisition_file)}


def test_highlighting_tree_nodes_never_changes_explicit_open_target(workspace):
    dialog, _state = workspace
    assert dialog.open_target.currentData() is None
    dialog.tree.setCurrentItem(dialog.tree.topLevelItem(0))
    assert dialog.open_target.currentData() is None


def test_image_button_starts_with_highlighted_or_dataset_linked_image(workspace, monkeypatch):
    dialog, _state = workspace
    entry = dataset_items(dialog.parsed)[0][1]
    entry["did"] = "linked-dataset"
    series = [{"raw_index": 4, "name": "first"},
              {"raw_index": 12, "name": "linked", "source_did": "linked-dataset"}]
    monkeypatch.setattr(dialog, "_gather_image_series_for_dialog", lambda **_kwargs: series)
    opened = []
    monkeypatch.setattr(dialog, "_open_obf_series_group", lambda indices, **_kw: opened.append(indices) or True)
    dataset = dialog.tree.topLevelItem(0).child(0)
    dialog.tree.setCurrentItem(dataset)
    dialog._view_images()
    assert opened[-1] == [12, 4]
    image = QTreeWidgetItem(["highlighted image"])
    dialog.tree.addTopLevelItem(image)
    dialog.nodeinfo[dialog._item_id(image)] = {"type": "image_series", "index": 4}
    dialog.tree.setCurrentItem(image)
    dialog._view_images()
    assert opened[-1] == [4, 12]


def test_folder_export_exclusions_are_visible_and_obey_folder_safety(workspace, tmp_path, acquisition_file, qtbot):
    dialog, _state = workspace
    folder = tmp_path / "batch"
    nested = folder / "sub" / "nested.msr"
    nested.parent.mkdir(parents=True)
    nested.write_bytes(acquisition_file.read_bytes())
    dialog.add_paths([folder])
    qtbot.waitUntil(lambda: str(nested) in dialog._sources, timeout=30000)
    item = dialog._sources[str(nested)]
    assert dialog.sources_tree.columnCount() == 2
    assert not item.flags() & Qt.ItemFlag.ItemIsUserCheckable
    dialog.export_scope.setCurrentIndex(2)
    dialog.out_dir_edit.setText(str(tmp_path / "out"))
    assert str(nested) not in {record["source"] for record in dialog._job().plan()["files"]}
    dialog.sources_tree.setCurrentItem(dialog._folders[str(folder)])
    dialog.recursive_check.setChecked(True)
    assert str(nested) in {record["source"] for record in dialog._job().plan()["files"]}
    dialog.out_dir_edit.setText(str(folder / "out"))
    with pytest.raises(ValueError, match="outside input"):
        dialog._job().plan()


@pytest.mark.skipif(os.name != "nt", reason="Windows paths ignore case")
def test_appending_case_variants_keeps_one_source(workspace):
    dialog, _state = workspace
    before = len(dialog._sources)
    dialog.add_paths([str(Path(dialog._current_path)).swapcase()])
    assert len(dialog._sources) == before


def _button(dialog, title):
    return next(button for button in dialog.findChildren(QPushButton) if button.text() == title)


def test_real_button_clicks_drop_the_signal_boolean(workspace, qtbot, monkeypatch):
    from minflux_viewer.ui.tools import sequence_viewer

    dialog, state = workspace
    errors, sequences, previews, scatters = [], [], [], []
    monkeypatch.setattr(QMessageBox, "critical", lambda *_args: errors.append(_args[-1]))
    monkeypatch.setattr(sequence_viewer, "open_sequence_window", lambda *args, **kwargs: sequences.append(args))
    monkeypatch.setattr(dialog, "_ctx_preview", lambda: previews.append(True))
    monkeypatch.setattr(dialog, "_plot_data", lambda *args: scatters.append(args))
    _button(dialog, "View acquisition sequence…").click()
    _button(dialog, "Preview selected data…").click()
    _button(dialog, "Localization scatter…").click()
    dialog._open_viewer_btn.click()
    qtbot.waitUntil(lambda: dialog._viewer_open_task is None, timeout=30000)
    assert sequences and previews and scatters
    assert len(state.datasets) == 1
    assert errors == []


def test_one_bead_button_opens_drift_positions_and_recorded_roi(workspace, qtbot):
    from minflux_viewer.core.acquisition_metadata import AcquisitionRoi
    from minflux_viewer.ui.tools.mbm_info_window import MbmInfoWindow

    dialog, _state = workspace
    entry = dataset_items(dialog.parsed)[0][1]
    points = entry["_mbm"]
    entry["_mbm"] = points[points["gri"] == points["gri"][0]]
    roi = AcquisitionRoi(str(entry["did"]), -1e-7, -2e-7, 1e-7, 2e-7)
    dialog.parsed["acquisition_rois"] = [roi]
    _button(dialog, "View mbm info…").click()
    qtbot.waitUntil(lambda: dialog._preview_task is None, timeout=30000)
    window = dialog._child_dialogs[-1]
    info = window.findChild(MbmInfoWindow)
    qtbot.addWidget(info)
    qtbot.waitUntil(info.isVisible, timeout=10000)
    assert info.isVisible() and len(info._beads) == 1
    assert info._tabs.count() == 2
    assert info._region.acquisition_rois == [roi]
    assert any(item.name() == "acquisition ROI 1" for item in info._region.plot.listDataItems())
    dialog._beads_drift_btn.click()
    qtbot.waitUntil(lambda: dialog._preview_task is None, timeout=30000)
    from minflux_viewer.plugins.msr_reader.beads_drift_dialog import BeadsDriftDialog
    assert any(child.findChild(BeadsDriftDialog) is not None for child in dialog._child_dialogs)


def test_inspection_splitter_and_pane_toggle_are_recoverable(workspace, qtbot):
    dialog, _state = workspace
    dialog.show()
    dialog.resize(1300, 1050)
    qtbot.waitUntil(lambda: dialog._content_split.sizes()[0] > 0)
    dialog._fit_content_space()
    assert dialog._content_split.sizes()[0] > dialog._content_split.sizes()[1]
    dialog._source_toggle.click()
    assert dialog._source_split.sizes()[0] == 0 and dialog._source_toggle.text() == ">"
    dialog._source_toggle.click()
    assert dialog._source_split.sizes()[0] > 0 and dialog._source_toggle.text() == "<"
    dialog.tasks.setCurrentIndex(1)
    qtbot.wait(10)
    dialog._fit_content_space()
    assert not dialog.export_tree.isVisible()
    assert dialog._export_fields_dialog.isAncestorOf(dialog.export_tree)
    dialog._content_split.setSizes([200, 600])
    assert dialog._content_split.sizes()[0] < dialog._content_split.sizes()[1]


def test_error_message_text_is_selectable(qtbot):
    from minflux_viewer.ui.widgets.text_select import enable_copyable_messages

    enable_copyable_messages()
    box = QMessageBox()
    qtbot.addWidget(box)
    box.setText("Example error details")
    box.show()
    assert box.textInteractionFlags() & Qt.TextInteractionFlag.TextSelectableByMouse
    assert box.textInteractionFlags() & Qt.TextInteractionFlag.TextSelectableByKeyboard
    box.close()


def test_metadata_messages_and_titles_include_the_node_breadcrumb(workspace, monkeypatch):
    dialog, _state = workspace
    dataset = dialog.tree.topLevelItem(0).child(0)
    mfx = next(dataset.child(i) for i in range(dataset.childCount()) if dataset.child(i).text(0) == "mfx")
    dialog.tree.setCurrentItem(mfx)
    dialogs = []
    messages = []
    monkeypatch.setattr(QMessageBox, "information", lambda *_args: messages.append(_args[-1]))
    monkeypatch.setattr(dialog, "_show_child_dialog", dialogs.append)
    dialog._ctx_show_metadata()
    expected = f"{dialog.tree.topLevelItem(0).text(0)} > {dataset.text(0)}"
    assert dialogs and expected + " > mfx" in dialogs[0].windowTitle()
    for window in dialogs:
        window.close()
    missing = QTreeWidgetItem(["no_attributes"])
    dataset.addChild(missing)
    dialog.tree.setCurrentItem(missing)
    dialog._ctx_show_metadata()
    assert messages and expected + " > no_attributes" in messages[0]


def test_multi_file_append_and_correction_replay_without_retaining_parses(workspace, acquisition_file, qtbot):
    dialog, _state = workspace
    second = acquisition_file.parent / "second.msr"
    second.write_bytes(acquisition_file.read_bytes())
    _key, entry = dataset_items(dialog.parsed)[0]
    recipe = apply_correction(entry["_mfx"], entry["_mbm"], [12], reference="centroid")
    entry["drift_correction"] = {key: recipe[key] for key in ("gris", "smooth_samples", "reference", "reference_offset")}
    expected = entry["_mfx"]["loc"].copy()
    dialog.add_paths([second])
    assert len(dialog._sources) == 2
    dialog.sources_tree.setCurrentItem(dialog._sources[str(second)])
    dialog.sources_tree.itemDoubleClicked.emit(dialog._sources[str(second)], 0)
    qtbot.waitUntil(lambda: dialog._worker is None, timeout=30000)
    assert dialog._current_path == str(second)
    dialog.sources_tree.setCurrentItem(dialog._sources[str(acquisition_file)])
    dialog.sources_tree.itemDoubleClicked.emit(dialog._sources[str(acquisition_file)], 0)
    qtbot.waitUntil(lambda: dialog._worker is None, timeout=30000)
    np.testing.assert_array_equal(dataset_items(dialog.parsed)[0][1]["_mfx"]["loc"], expected)
    assert all("datasets" not in state for state in dialog._source_state.values())


def test_empty_folder_is_retained_and_can_be_collapsed(workspace, tmp_path, qtbot):
    dialog, _state = workspace
    empty = tmp_path / "empty"
    empty.mkdir()
    dialog.add_paths([empty])
    qtbot.waitUntil(lambda: "0 MSR" in dialog._status.text(), timeout=10000)
    node = dialog._folders[str(empty)]
    assert node.childCount() == 0
    node.setExpanded(False)
    assert not node.isExpanded()


def test_direct_vendor_preference_imports_complete_data_without_reader(acquisition_file, qtbot):
    from minflux_viewer.ui.main_window import MainWindow

    state = AppState()
    state.prefs["file"]["msr_open_mode"] = "direct"
    state.prefs["data"].update(compute_local_density=False, compute_loc_prec=False,
                               show_render=False, show_data_info=False)
    window = MainWindow(state)
    qtbot.addWidget(window)
    window._open_msr_dialog(str(acquisition_file))
    qtbot.waitUntil(lambda: len(state.datasets) == 1, timeout=30000)
    assert not getattr(window, "_plugin_msr_reader_dialogs", [])
    assert state.datasets[0].metadata["mbm_used"] == ["R113", "R200"]
    assert state.datasets[0].metadata["msr_source_size"] == acquisition_file.stat().st_size
    window.close()


def test_direct_image_only_uses_the_shared_image_registry_key(qapp, monkeypatch, tmp_path):
    from types import SimpleNamespace

    from minflux_viewer.ui.controllers.file_open_controller import _install_direct_msr

    opened = []
    source = object()
    monkeypatch.setattr("minflux_viewer.core.obf_image_source.ObfImageSource", lambda _path: source)
    owner = SimpleNamespace(_state=SimpleNamespace(log=lambda *_args: None),
                            _open_image_viewer=lambda image, key: opened.append((image, key)))
    path = tmp_path / "images.msr"
    _install_direct_msr(owner, [], {"image_series": [{"raw_index": 1}]}, path, [])
    assert opened == [(source, f"{path.resolve()}#obf-images")]


def test_reader_cancel_prevents_application_shutdown(qtbot):
    from types import SimpleNamespace

    from minflux_viewer.ui.main_window import MainWindow

    window = MainWindow(AppState())
    qtbot.addWidget(window)
    window._plugin_msr_reader_dialogs = [SimpleNamespace(confirm_close=lambda: False)]
    assert not window.close()
    assert not window._is_shutting_down
    window._plugin_msr_reader_dialogs = []
    assert window.close()
