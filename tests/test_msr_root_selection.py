"""Parsed file views retain source identity across selection, ordering and export."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QDialog, QFileDialog, QMenu
from scipy.io import loadmat

from minflux_viewer.msr.entry_identity import dataset_items
from tests import test_msr_workspace as fixtures

acquisition_file = fixtures.acquisition_file
workspace = fixtures.workspace


@pytest.fixture
def two_sources(workspace, acquisition_file, tmp_path, qtbot):
    dialog, state = workspace
    first = dialog.tree.topLevelItem(0)
    first_entry = dataset_items(dialog.parsed)[0][1]
    second_path = acquisition_file.parent / "two.msr"
    second_path.write_bytes(acquisition_file.read_bytes())
    dialog.add_paths([second_path])
    dialog.sources_tree.setCurrentItem(dialog._sources[str(second_path)])
    dialog.sources_tree.itemDoubleClicked.emit(dialog._sources[str(second_path)], 0)
    qtbot.waitUntil(lambda: dialog._worker is None, timeout=30000)
    second = dialog.tree.topLevelItem(1)
    second_entry = dataset_items(dialog.parsed)[0][1]
    second_entry["_mbm"]["xyz"] += 1e-6
    return dialog, state, first, first_entry, second, second_entry


@pytest.fixture
def six_sources(workspace, acquisition_file, qtbot):
    dialog, state = workspace
    paths = [acquisition_file.parent / f"file_{index}.msr" for index in range(1, 6)]
    for path in paths:
        path.write_bytes(acquisition_file.read_bytes())
    dialog.add_paths(paths)
    dialog._parse_inputs([dialog._sources[str(path)] for path in paths])
    qtbot.waitUntil(lambda: dialog._worker is None and not dialog._parse_queue, timeout=30000)
    roots = [dialog.tree.topLevelItem(i) for i in range(6)]
    dialog._fold_all_roots()
    dialog.show()
    return dialog, state, roots


@pytest.mark.parametrize("action,expected", [
    ("to Top", [2, 3, 0, 1, 4, 5]),
    ("Up", [0, 2, 3, 1, 4, 5]),
    ("Down", [0, 1, 4, 2, 3, 5]),
    ("to Bottom", [0, 1, 4, 5, 2, 3]),
    ("Remove", [0, 1, 4, 5]),
    ("Duplicate", None),
])
def test_context_actions_keep_ctrl_selected_file_roots(six_sources, qtbot, monkeypatch, action, expected):
    dialog, state, roots = six_sources
    sources = list(dialog._sources)
    before = {path: Path(path).read_bytes() for path in sources}
    for index in (2, 3):
        qtbot.mouseClick(dialog.tree.viewport(), Qt.MouseButton.LeftButton,
                         modifier=Qt.KeyboardModifier.ControlModifier if index == 3 else Qt.KeyboardModifier.NoModifier,
                         pos=dialog.tree.visualItemRect(roots[index]).center())
    assert dialog._selected_roots() == roots[2:4]
    # Right-click another selected file, rather than the current cursor's file.
    position = dialog.tree.visualItemRect(roots[2]).center()
    qtbot.mouseClick(dialog.tree.viewport(), Qt.MouseButton.RightButton, pos=position)

    def choose(menu, _position):
        assert dialog._selected_roots() == roots[2:4]
        for entry in menu.actions():
            if entry.text() == action:
                return entry
            if entry.menu() is not None:
                for child in entry.menu().actions():
                    if child.text() == action:
                        return child
        pytest.fail(f"Missing context action: {action}")

    monkeypatch.setattr(QMenu, "exec", choose)
    dialog._show_context_menu(position)
    actual = [dialog.tree.topLevelItem(i) for i in range(dialog.tree.topLevelItemCount())]
    if action == "Duplicate":
        assert len(actual) == 8
        assert [root for root in actual if root in roots] == roots
        duplicates = [root for root in actual if root not in roots]
        assert dialog._selected_roots() == duplicates
        assert [dialog._root_path(root) for root in duplicates] == [dialog._root_path(root) for root in roots[2:4]]
        assert len(dialog._parsed_sources) == 6
        for original, duplicate in zip(roots[2:4], duplicates):
            path = dialog._root_path(original)
            original_entry = dataset_items(dialog._parsed_sources[path])[0][1]
            assert dialog.nodeinfo[dialog._item_id(duplicate.child(0))]["zroot"] is original_entry["zroot"]
    else:
        assert actual == [roots[i] for i in expected]
        if action != "Remove":
            assert dialog._selected_roots() == roots[2:4]
        else:
            assert len(dialog._parsed_sources) == 4
    assert list(dialog._sources) == sources and not state.datasets
    assert all(Path(path).read_bytes() == data for path, data in before.items())


@pytest.mark.parametrize("click_unselected", [False, True])
def test_context_menu_preserves_shift_selection_or_targets_unselected_file(six_sources, qtbot, monkeypatch, click_unselected):
    dialog, _state, roots = six_sources
    qtbot.mouseClick(dialog.tree.viewport(), Qt.MouseButton.LeftButton,
                     pos=dialog.tree.visualItemRect(roots[1]).center())
    qtbot.mouseClick(dialog.tree.viewport(), Qt.MouseButton.LeftButton,
                     modifier=Qt.KeyboardModifier.ShiftModifier,
                     pos=dialog.tree.visualItemRect(roots[3]).center())
    assert dialog._selected_roots() == roots[1:4]
    target = roots[5] if click_unselected else roots[1]
    expected = [target] if click_unselected else roots[1:4]
    monkeypatch.setattr(QMenu, "exec", lambda *_a: None)
    dialog._show_context_menu(dialog.tree.visualItemRect(target).center())
    assert dialog._selected_roots() == expected


def test_drift_button_follows_older_selected_file(two_sources, monkeypatch, qtbot):
    dialog, state, first, first_entry, _second, _second_entry = two_sources
    dialog.tree.setCurrentItem(first.child(0))
    window = dialog._view_mbm()
    qtbot.waitUntil(lambda: dialog._preview_task is None, timeout=30000)
    assert len(window._data) == 1
    point = first_entry["_mbm"]
    bead = window._data[0]["beads"][0]
    np.testing.assert_allclose(bead["pos_nm"], np.median(point["xyz"][point["gri"] == bead["gri"]], axis=0) * 1e9)
    assert not state.datasets


def test_multi_selected_sources_plot_each_without_conflating_bead_ids(two_sources, qtbot):
    dialog, _state, first, _entry, second, _other = two_sources
    dialog.tree.clearSelection()
    first.child(0).setSelected(True)
    second.child(0).setSelected(True)
    window = dialog._view_mbm()
    qtbot.waitUntil(lambda: dialog._preview_task is None, timeout=30000)
    assert window.sources.count() == 2
    assert len(window._data) == 1
    assert window._beads._tabs.count() == 1
    first_path, second_path = dialog._root_path(first), dialog._root_path(second)
    observed = {window.path: window._data[0]["beads"][0]["pos_nm"].copy()}
    target = first_path if window.path != first_path else second_path
    window.sources.setCurrentIndex(window.sources.findData(target))
    qtbot.waitUntil(lambda: dialog._preview_task is None, timeout=30000)
    observed[target] = window._data[0]["beads"][0]["pos_nm"].copy()
    assert set(observed) == {first_path, second_path}
    assert np.linalg.norm(observed[first_path] - observed[second_path]) > 100


def test_management_is_only_for_file_roots_and_never_changes_source(two_sources):
    dialog, _state, first, entry, second, _other = two_sources
    paths = list(dialog._sources)
    originals = {path: Path(path).read_bytes() for path in paths}
    assert dialog._root_management_actions(QMenu(), first.child(0)) == {}
    dialog.tree.setCurrentItem(first)
    menu = QMenu()
    dialog._root_management_actions(menu, first)
    assert [action.text() for action in menu.actions() if not action.isSeparator()] == [
        "Open file location", "Remove", "Duplicate", "Move"]
    dialog._duplicate_parsed_roots()
    duplicate = dialog.tree.topLevelItem(1)
    assert dialog._root_path(duplicate) == paths[0]
    assert len(dialog._parsed_sources) == 2
    assert dataset_items(dialog._parsed_sources[paths[0]])[0][1]["_mfx"] is entry["_mfx"]
    dialog._move_parsed_roots("bottom")
    assert dialog.tree.topLevelItem(2) is duplicate
    dialog.tree.clearSelection()
    dialog.tree.setCurrentItem(first)
    dialog._remove_parsed_roots()
    assert dialog.tree.topLevelItemCount() == 2
    assert paths[0] in dialog._parsed_sources
    assert list(dialog._sources) == paths
    assert all(Path(path).read_bytes() == content for path, content in originals.items())
    # The same move primitive is used by a drop; file roots never become children.
    dialog.tree.move_roots([duplicate, second], 0)
    assert all(dialog.tree.topLevelItem(i).parent() is None for i in range(2))


def test_removing_last_view_keeps_input_and_replays_on_explicit_parse(two_sources, qtbot):
    dialog, _state, first, _entry, _second, _other = two_sources
    path = dialog._root_path(first)
    dialog.tree.setCurrentItem(first)
    dialog._remove_parsed_roots()
    assert path in dialog._sources and path not in dialog._parsed_sources
    dialog._parse_inputs([dialog._sources[path]])
    qtbot.waitUntil(lambda: dialog._worker is None, timeout=30000)
    assert path in dialog._parsed_sources
    assert dialog.tree.topLevelItemCount() == 2


def test_fields_dialog_targets_selected_files_and_cancel_is_atomic(two_sources, monkeypatch):
    dialog, _state, first, _entry, second, _other = two_sources
    dialog.tree.setCurrentItem(first.child(0))
    before = copy.deepcopy(dialog.field_selection)
    opened = []
    def choose():
        opened.extend(dialog._export_contents.trees)
        dialog.export_tree.topLevelItem(0).setCheckState(0, Qt.CheckState.Unchecked)
        return QDialog.DialogCode.Rejected
    monkeypatch.setattr(dialog._export_fields_dialog, "exec", choose)
    dialog._edit_export_contents()
    assert opened == [dialog._root_path(first)]
    assert dialog.field_selection == before
    dialog.tree.clearSelection()
    first.setSelected(True)
    second.setSelected(True)
    monkeypatch.setattr(dialog._export_fields_dialog, "exec", lambda: QDialog.DialogCode.Accepted)
    dialog._edit_export_contents()
    assert len(dialog._export_contents.trees) == 2


def test_array_export_mat_keeps_selected_values(workspace, tmp_path, monkeypatch):
    dialog, _state = workspace
    entry = dataset_items(dialog.parsed)[0][1]
    pending = [dialog.tree.topLevelItem(0)]
    while pending:
        item = pending.pop()
        if dialog.fullpath_by_item.get(dialog._item_id(item)) == "mfx/loc":
            break
        pending.extend(item.child(i) for i in range(item.childCount()))
    else:
        pytest.fail("No localization field in native parsed tree")
    dialog.tree.setCurrentItem(item)
    output = tmp_path / "selected.mat"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_a: (str(output), ""))
    dialog._ctx_export("mat")
    np.testing.assert_array_equal(loadmat(output)["data"], entry["_mfx"]["loc"])


def test_horizontal_columns_put_owned_images_under_dataset(workspace):
    dialog, _state = workspace
    entry = dataset_items(dialog.parsed)[0][1]
    dialog.parsed["image_series"] = [{"raw_index": 3, "name": "linked", "source_did": entry["did"]},
                                      {"raw_index": 4, "name": "parallel"}]
    dialog.component_checks["mbm"].setChecked(False)
    dialog._fill_export_tree()
    trees = dialog._export_contents.trees[dialog._current_path]
    assert len(trees) == 2
    dataset = trees[0].topLevelItem(0)
    groups = {dataset.child(i).text(0): dataset.child(i) for i in range(dataset.childCount())}
    assert groups["Image series"].child(0).text(0) == "linked"
    assert groups["mbm fields"].isDisabled()
    assert trees[1].topLevelItem(0).child(0).child(0).text(0) == "parallel"
    # Global-off remembers checked MBM fields; it does not erase the refinement.
    assert groups["mbm fields"].child(0).checkState(0) == Qt.CheckState.Checked


def test_accepted_choices_and_working_arrays_follow_source_on_revisit(two_sources, monkeypatch):
    dialog, _state, first, entry, second, _other = two_sources
    dialog.tree.setCurrentItem(first.child(0))
    first_path = dialog._current_path
    def choose():
        dialog.export_tree.topLevelItem(0).setCheckState(0, Qt.CheckState.Unchecked)
        return QDialog.DialogCode.Accepted
    monkeypatch.setattr(dialog._export_fields_dialog, "exec", choose)
    dialog._edit_export_contents()
    key = dataset_items(dialog.parsed)[0][0]
    assert not dialog.field_selection[key]["checked"]
    entry["_mfx"]["loc"] += 2e-8
    expected = entry["_mfx"]["loc"].copy()
    dialog.tree.setCurrentItem(second.child(0))
    assert not dialog.field_selection
    # Resolve an older source's field even while another source is active.
    np.testing.assert_array_equal(dialog._load_array_for_path(entry["zroot"], "mfx/loc"), expected)
    dialog.tree.setCurrentItem(first.child(0))
    assert dialog._current_path == first_path and not dialog.field_selection[key]["checked"]
    np.testing.assert_array_equal(dataset_items(dialog.parsed)[0][1]["_mfx"]["loc"], expected)


def test_scatter_and_sequences_include_both_selected_sources(two_sources, monkeypatch):
    from minflux_viewer.ui.tools import sequence_viewer
    dialog, _state, first, _entry, second, _other = two_sources
    dialog.tree.clearSelection()
    first.child(0).setSelected(True)
    second.child(0).setSelected(True)
    scatters, sequences = [], []
    monkeypatch.setattr(dialog, "_plot_data", lambda *args: scatters.append(args))
    monkeypatch.setattr(sequence_viewer, "open_sequence_window", lambda _owner, sources, **_kw: sequences.extend(sources))
    dialog._preview_localizations()
    dialog._view_sequence()
    assert len(scatters) == 2
    assert {source.origin for source in sequences} == {dialog._root_path(first), dialog._root_path(second)}
    assert len(sequences) == 4


def test_drift_correction_callback_keeps_the_previewed_dataset_targets(workspace, monkeypatch, qtbot):
    dialog, _state = workspace
    key = dataset_items(dialog.parsed)[0][0]
    window = dialog._view_mbm()
    qtbot.waitUntil(lambda: dialog._preview_task is None, timeout=30000)
    for gri in window._beads._gri_checked:
        window._beads._on_toggle(gri, gri == 12)
    seen = []
    monkeypatch.setattr(dialog, "_start_inspection_task", lambda work, _done, *_a, **_kw: work(lambda _message: None))
    monkeypatch.setattr("minflux_viewer.plugins.msr_reader.mbm_workspace.prepare_drift",
                        lambda entries, gris, _report: seen.append((entries, gris)))
    window._beads._drift_correction([12])
    assert [entry[0] for entry in seen[0][0]] == [key]
    assert seen[0][1] == {12}


def test_source_pane_revisit_reuses_the_existing_parse(two_sources):
    dialog, _state, first, entry, _second, _other = two_sources
    path = dialog._root_path(first)
    dialog.sources_tree.setCurrentItem(dialog._sources[path])
    dialog.sources_tree.itemDoubleClicked.emit(dialog._sources[path], 0)
    assert dialog._worker is None
    assert dialog.parsed is dialog._parsed_sources[path]
    assert dataset_items(dialog.parsed)[0][1] is entry
    assert dialog.tree.topLevelItemCount() == 2


def test_removing_active_input_does_not_restore_discarded_recipes(two_sources, monkeypatch):
    from PyQt6.QtWidgets import QMessageBox
    dialog, _state, first, entry, second, _other = two_sources
    path = dialog._root_path(first)
    other_path = dialog._root_path(second)
    dialog.sources_tree.setCurrentItem(dialog._sources[path])
    dialog.sources_tree.itemDoubleClicked.emit(dialog._sources[path], 0)
    entry["drift_correction"] = {"gris": [12]}
    monkeypatch.setattr(QMessageBox, "question", lambda *_a, **_kw: QMessageBox.StandardButton.Yes)
    dialog._remove_sources()
    assert path not in dialog._sources and path not in dialog._source_state
    assert path not in dialog._parsed_sources
    assert dialog._worker is None and dialog._current_path == other_path
    assert dialog.tree.topLevelItemCount() == 1


def test_selected_source_wins_when_current_cursor_is_unselected(two_sources, monkeypatch, qtbot):
    dialog, _state, first, entry, second, _other = two_sources
    dialog.tree.setCurrentItem(second.child(0))
    dialog.tree.clearSelection()
    first.child(0).setSelected(True)
    assert dialog.tree.currentItem() is second.child(0)
    assert dialog._context_entry()[1] is entry
    dialog.tree.setCurrentItem(second.child(0))
    dialog.tree.clearSelection()
    first.child(0).setSelected(True)
    window = dialog._view_mbm()
    qtbot.waitUntil(lambda: dialog._preview_task is None, timeout=30000)
    assert window.path == dialog._root_path(first)
    bead = window._data[0]["beads"][0]
    points = entry["_mbm"]
    np.testing.assert_allclose(bead["pos_nm"], np.median(points["xyz"][points["gri"] == bead["gri"]], axis=0) * 1e9)


def test_multi_array_export_never_overwrites_a_sibling_with_the_same_stem(two_sources, monkeypatch, tmp_path):
    dialog, _state, first, entry, second, other = two_sources
    items = []
    for root in (first, second):
        pending = [root]
        while pending:
            item = pending.pop()
            if dialog.fullpath_by_item.get(dialog._item_id(item)) == "mfx/loc":
                items.append(item)
                break
            pending.extend(item.child(i) for i in range(item.childCount()))
    entry["_mfx"]["loc"] += 1e-6
    monkeypatch.setattr(dialog, "_selected_array_items", lambda: items)
    monkeypatch.setattr(dialog, "_safe_export_stem", lambda *_a: "same")
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_a: str(tmp_path))
    dialog._ctx_export("mat")
    np.testing.assert_array_equal(loadmat(tmp_path / "same.mat")["data"], entry["_mfx"]["loc"])
    np.testing.assert_array_equal(loadmat(tmp_path / "same_2.mat")["data"], other["_mfx"]["loc"])


def test_dataset_choice_disambiguates_identical_filenames_by_source_path(workspace, acquisition_file, monkeypatch, qtbot):
    from PyQt6.QtWidgets import QInputDialog
    dialog, _state = workspace
    first = dialog.tree.topLevelItem(0)
    second_path = acquisition_file.parent / "another_folder" / acquisition_file.name
    second_path.parent.mkdir()
    second_path.write_bytes(acquisition_file.read_bytes())
    dialog.add_paths([second_path])
    dialog.sources_tree.setCurrentItem(dialog._sources[str(second_path)])
    dialog.sources_tree.itemDoubleClicked.emit(dialog._sources[str(second_path)], 0)
    qtbot.waitUntil(lambda: dialog._worker is None, timeout=30000)
    second = dialog.tree.topLevelItem(1)
    other = dataset_items(dialog.parsed)[0][1]
    dialog.tree.clearSelection()
    first.child(0).setSelected(True)
    second.child(0).setSelected(True)
    seen = []
    def choose(_parent, _title, _label, titles, *_args):
        seen.extend(titles)
        return titles[1], True
    monkeypatch.setattr(QInputDialog, "getItem", choose)
    assert dialog._context_entry()[1] is other
    assert len(set(seen)) == 2
    assert dialog._root_path(first) in seen[0] and dialog._root_path(second) in seen[1]
