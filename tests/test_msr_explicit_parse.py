"""Input selection stays cheap; explicit actions populate and manage parsed views."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from PyQt6.QtCore import QItemSelectionModel, QPoint, QPointF, Qt
from PyQt6.QtGui import QDragEnterEvent, QDropEvent, QPainter, QPixmap
from PyQt6.QtWidgets import QDialog, QFileDialog, QListView, QMenu, QStyleOptionViewItem

from minflux_viewer.plugins.msr_reader.workspace import MsrWorkspaceDialog
from tests import test_msr_workspace as fixtures

acquisition_file = fixtures.acquisition_file
workspace = fixtures.workspace


@pytest.fixture
def empty_reader(qtbot, tmp_path, monkeypatch):
    monkeypatch.setattr(MsrWorkspaceDialog, "_settings_path", lambda self: tmp_path / "settings.json")
    dialog = MsrWorkspaceDialog()
    qtbot.addWidget(dialog)
    yield dialog
    dialog.close()


def _settled(dialog):
    return dialog._worker is None and not dialog._parse_queue and not dialog._pending_parse_folders


def _copy(source, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(source.read_bytes())
    return path


def test_add_select_and_click_never_parse(empty_reader, acquisition_file, tmp_path, qtbot):
    dialog = empty_reader
    folder = tmp_path / "folder"
    nested = _copy(acquisition_file, folder / "sub" / "nested.msr")
    dialog.add_paths([acquisition_file, folder])
    qtbot.waitUntil(lambda: str(nested) in dialog._sources, timeout=10000)
    dialog.show()
    item = dialog._sources[str(acquisition_file)]
    dialog.sources_tree.setCurrentItem(item)
    qtbot.mouseClick(dialog.sources_tree.viewport(), Qt.MouseButton.LeftButton,
                     pos=dialog.sources_tree.visualItemRect(item).center())
    dialog.sources_tree.setCurrentItem(dialog._sources[str(nested)])
    dialog._folders[str(folder)].setSelected(True)
    qtbot.wait(20)
    assert not dialog.parsed and not dialog._current_path and _settled(dialog)
    assert dialog.tree.topLevelItemCount() == 0
    dialog.sources_tree.scrollToItem(item)
    qtbot.mouseDClick(dialog.sources_tree.viewport(), Qt.MouseButton.LeftButton,
                      pos=dialog.sources_tree.visualItemRect(item).center())
    qtbot.waitUntil(lambda: _settled(dialog), timeout=10000)
    assert list(dialog._parsed_sources) == [str(acquisition_file)]


def test_both_pickers_accept_multiple_inputs(empty_reader, acquisition_file, tmp_path, monkeypatch):
    dialog = empty_reader
    second = _copy(acquisition_file, tmp_path / "two.msr")
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *_a: ([str(acquisition_file), str(second)], ""))
    dialog._browse_files()
    folders = [tmp_path / "A", tmp_path / "B"]
    for folder in folders:
        folder.mkdir()

    def choose(picker):
        assert picker.testOption(QFileDialog.Option.DontUseNativeDialog)
        picker.setDirectory(str(tmp_path))
        view = picker.findChild(QListView, "listView")
        assert view.selectionMode() == QListView.SelectionMode.ExtendedSelection
        for folder in folders:
            index = view.model().index(str(folder))
            assert index.isValid()
            view.selectionModel().select(index, QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows)
        assert {Path(path) for path in picker.selectedFiles()} == set(folders)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(QFileDialog, "exec", choose)
    dialog._browse_folder()
    assert set(dialog._folders) == {str(folder) for folder in folders}
    assert set(dialog._sources) == {str(acquisition_file), str(second)}
    assert not dialog.parsed


def test_folder_parse_waits_for_scan_and_deduplicates_explicit_files(empty_reader, acquisition_file, tmp_path, qtbot):
    dialog = empty_reader
    folder = tmp_path / "batch"
    first = _copy(acquisition_file, folder / "one.msr")
    nested = _copy(acquisition_file, folder / "sub" / "two.msr")
    dialog.add_paths([first, folder])
    dialog._parse_inputs([dialog._folders[str(folder)], dialog._sources[str(first)]])
    qtbot.waitUntil(lambda: _settled(dialog), timeout=10000)
    assert set(dialog._parsed_sources) == {str(first), str(nested)}
    assert dialog.tree.topLevelItemCount() == 2
    dialog._parse_inputs([dialog._folders[str(folder)]])
    qtbot.waitUntil(lambda: _settled(dialog), timeout=10000)
    assert dialog.tree.topLevelItemCount() == 2


def test_incomplete_folder_inventory_is_never_parsed(empty_reader, acquisition_file, qtbot, monkeypatch):
    from types import SimpleNamespace

    from minflux_viewer.plugins.msr_reader import workspace as module

    dialog = empty_reader
    errors = []
    monkeypatch.setattr(dialog, "_error", errors.append)
    monkeypatch.setattr(module, "scan_folder", lambda *_a, **_kw: SimpleNamespace(truncated=True))
    dialog.add_paths([acquisition_file, acquisition_file.parent])
    node = dialog._folders[str(acquisition_file.parent)]
    dialog._parse_inputs([node])
    qtbot.waitUntil(lambda: not dialog._scanning_folders, timeout=10000)
    dialog._parse_inputs([node])
    assert len(errors) == 2 and not dialog.parsed and _settled(dialog)


@pytest.mark.parametrize("title", ["Parse MSR file", "Open file location", "Remove"])
def test_source_menu_uses_whole_selection(empty_reader, acquisition_file, tmp_path, qtbot, monkeypatch, title):
    dialog = empty_reader
    folder = tmp_path / "batch"
    nested = _copy(acquisition_file, folder / "sub" / "two.msr")
    dialog.add_paths([acquisition_file, folder])
    qtbot.waitUntil(lambda: str(nested) in dialog._sources, timeout=10000)
    first = dialog._sources[str(acquisition_file)]
    node = dialog._folders[str(folder)]
    dialog.sources_tree.setCurrentItem(first)
    node.setSelected(True)
    locations = []
    monkeypatch.setattr(dialog, "_open_source_location", locations.append)

    def choose(menu, _pos):
        actions = menu.actions()
        assert [action.text() for action in actions] == ["Parse MSR file", "Open file location", "Remove"]
        return next(action for action in actions if action.text() == title)

    monkeypatch.setattr(QMenu, "exec", choose)
    dialog.show()
    dialog._source_menu(dialog.sources_tree.visualItemRect(node).center())
    qtbot.waitUntil(lambda: _settled(dialog), timeout=10000)
    if title == "Parse MSR file":
        assert set(dialog._parsed_sources) == {str(acquisition_file), str(nested)}
    elif title == "Open file location":
        assert len(locations) == 2 and first in locations and node in locations
    else:
        assert not dialog._sources and not dialog._folders
        assert acquisition_file.exists() and nested.exists()


def test_source_drag_parses_nested_folder_without_adding_an_input(empty_reader, acquisition_file, tmp_path, qtbot):
    dialog = empty_reader
    folder = tmp_path / "batch"
    nested = _copy(acquisition_file, folder / "sub" / "two.msr")
    dialog.add_paths([folder])
    qtbot.waitUntil(lambda: str(nested) in dialog._sources, timeout=10000)
    sub = dialog._sources[str(nested)].parent()
    mime = dialog.sources_tree.mimeData([sub, dialog._sources[str(nested)]])
    before = set(dialog._folders)
    enter = QDragEnterEvent(QPoint(2, 2), Qt.DropAction.CopyAction, mime,
                            Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    dialog.tree.dragEnterEvent(enter)
    assert enter.isAccepted()
    drop = QDropEvent(QPointF(2, 2), Qt.DropAction.CopyAction, mime,
                      Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    dialog.tree.dropEvent(drop)
    assert drop.isAccepted()
    qtbot.waitUntil(lambda: _settled(dialog), timeout=10000)
    assert set(dialog._folders) == before
    assert list(dialog._parsed_sources) == [str(nested)]
    assert sub.parent() is dialog._folders[str(folder)]


def test_fold_and_header_toggle_restore_expansion(workspace):
    dialog, _state = workspace
    root = dialog.tree.topLevelItem(0)
    nodes = list(dialog._descendants(root))
    deep = next(item for item, path in nodes if len(path) >= 3 and item.childCount())
    deep.setExpanded(True)
    expected = {path for item, path in nodes if item.isExpanded()}
    dialog._fold_all_roots()
    dialog._fold_all_roots()
    assert not root.isExpanded() and not any(item.isExpanded() for item, _path in nodes)
    dialog.tree.header().sectionDoubleClicked.emit(1)
    assert not root.isExpanded()
    dialog.tree.header().sectionDoubleClicked.emit(0)
    assert root.isExpanded()
    assert {path for item, path in nodes if item.isExpanded()} == expected
    dialog.tree.header().sectionDoubleClicked.emit(0)
    assert not root.isExpanded()


def test_parsed_root_drop_still_reorders_without_nesting(workspace):
    dialog, _state = workspace
    first = dialog.tree.topLevelItem(0)
    dialog.tree.setCurrentItem(first)
    dialog._duplicate_parsed_roots()
    second = dialog.tree.topLevelItem(1)
    dialog._fold_all_roots()
    dialog.show()
    dialog.tree.setCurrentItem(first)
    position = dialog.tree.visualItemRect(second).bottomLeft()

    class RootDrop(QDropEvent):
        def source(self):
            return dialog.tree

    event = RootDrop(QPointF(position), Qt.DropAction.MoveAction, dialog.sources_tree.mimeData([]),
                     Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    dialog.tree.dropEvent(event)
    assert event.isAccepted()
    assert dialog.tree.topLevelItem(1) is first and first.parent() is None
    assert second.parent() is None and len(dialog._sources) == 1


def test_empty_area_menu_and_remove_all_keep_inputs_and_recipes(workspace, monkeypatch, qtbot):
    from PyQt6.QtWidgets import QWidget

    from minflux_viewer.ui.common.modeless import show_modeless

    dialog, state = workspace
    root = dialog.tree.topLevelItem(0)
    dialog.tree.setCurrentItem(root)
    dialog._duplicate_parsed_roots()
    path = dialog._current_path
    entry = dialog.parsed["datasets"][0]
    result = fixtures.apply_correction(entry["_mfx"], entry["_mbm"], [12], reference="centroid")
    entry["drift_correction"] = {key: result[key] for key in ("gris", "smooth_samples", "reference", "reference_offset")}
    expected = entry["_mfx"]["loc"].copy()
    inputs = list(dialog._sources)
    before = Path(path).read_bytes()
    dialog.tree.collapseAll()
    dialog.show()
    preview = QWidget()
    qtbot.addWidget(preview)
    show_modeless(preview, dialog)

    def choose(menu, _pos):
        assert [action.text() for action in menu.actions()] == ["Expand all", "Fold all", "Remove all"]
        return menu.actions()[2]

    monkeypatch.setattr(QMenu, "exec", choose)
    dialog._show_context_menu(QPoint(5, dialog.tree.viewport().height() - 3))
    assert dialog.tree.topLevelItemCount() == 0 and not dialog._parsed_sources and not dialog.parsed
    assert list(dialog._sources) == inputs and dialog._source_state[path]["corrections"]
    assert not state.datasets and Path(path).read_bytes() == before
    assert not preview.isVisible()
    dialog._parse_inputs([dialog._sources[path]])
    qtbot.waitUntil(lambda: _settled(dialog), timeout=10000)
    fixtures.np.testing.assert_array_equal(dialog.parsed["datasets"][0]["_mfx"]["loc"], expected)


def test_parse_queue_continues_after_bad_source(empty_reader, acquisition_file, tmp_path, qtbot, monkeypatch):
    from minflux_viewer import msr

    dialog = empty_reader
    broken = tmp_path / "broken.msr"
    broken.write_bytes(b"not an MSR")
    original = msr.parse_msr_general

    def parse(path, *args, **kwargs):
        if Path(path) == broken:
            raise OSError("Source read failed")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(msr, "parse_msr_general", parse)
    dialog.add_paths([broken, acquisition_file])
    dialog._parse_inputs(list(dialog._sources.values()))
    qtbot.waitUntil(lambda: _settled(dialog), timeout=10000)
    assert list(dialog._parsed_sources) == [str(acquisition_file)]
    assert dialog.sources_tree.isEnabled() and dialog.tree.isEnabled()


def test_single_file_expands_but_later_additions_stay_folded(empty_reader, acquisition_file, tmp_path, qtbot):
    dialog = empty_reader
    second = _copy(acquisition_file, tmp_path / "second.msr")
    dialog.add_paths([acquisition_file, second])
    dialog._parse_inputs([dialog._sources[str(acquisition_file)]])
    qtbot.waitUntil(lambda: _settled(dialog), timeout=10000)
    assert dialog.tree.topLevelItem(0).isExpanded()
    dialog._parse_inputs([dialog._sources[str(second)]])
    qtbot.waitUntil(lambda: _settled(dialog), timeout=10000)
    assert dialog.tree.topLevelItem(0).isExpanded()
    assert not dialog.tree.topLevelItem(1).isExpanded()
    dialog._expand_all_roots()
    assert all(dialog.tree.topLevelItem(i).isExpanded() for i in range(2))


@pytest.mark.parametrize("folders", [False, True])
def test_batch_open_into_empty_content_folds_even_the_first_file(empty_reader, acquisition_file, tmp_path, qtbot, folders):
    dialog = empty_reader
    paths = [_copy(acquisition_file, tmp_path / str(i) / "file.msr") for i in range(2)]
    dialog.add_paths([path.parent for path in paths] if folders else paths)
    items = list(dialog._folders.values()) if folders else list(dialog._sources.values())
    dialog._parse_inputs(items)
    qtbot.waitUntil(lambda: _settled(dialog), timeout=10000)
    assert dialog.tree.topLevelItemCount() == 2
    assert all(not dialog.tree.topLevelItem(i).isExpanded() for i in range(2))


@pytest.mark.parametrize("position", ["start", "end", "middle"])
def test_file_name_rendering_fits_and_reveals_more_on_column_resize(workspace, monkeypatch, position):
    dialog, state = workspace
    dialog.show()
    root = dialog.tree.topLevelItem(0)
    original = "abcdefghijklmnopqrstuvwxyz_" * 8 + ".msr"
    root.setText(0, original)
    state.prefs["plugin"].update(msr_file_name_omit_position=position, msr_omit_long_file_names=True)
    texts = []
    style = dialog.tree.style()
    monkeypatch.setattr(style, "drawControl", lambda _element, option, *_args: texts.append(option.text))

    def painted(width):
        dialog.tree.setColumnWidth(0, width)
        index = dialog.tree.indexFromItem(root)
        option = QStyleOptionViewItem()
        option.initFrom(dialog.tree)
        option.rect = dialog.tree.visualRect(index)
        option.widget = dialog.tree
        pixmap = QPixmap(width, 40)
        painter = QPainter(pixmap)
        try:
            dialog.tree.itemDelegate().paint(painter, option, index)
        finally:
            painter.end()
        return texts[-1]

    narrow, wider = painted(130), painted(290)
    assert len(narrow) < len(wider) < len(original)
    assert "…" in narrow and "…" in wider
    assert dialog.tree.fontMetrics().horizontalAdvance(narrow) <= 130
    if position == "start":
        assert narrow.startswith("…") and narrow.endswith(".msr")
    elif position == "end":
        assert narrow.startswith("abc") and narrow.endswith("….msr")
    else:
        first, last = narrow.split("…")
        assert first and last and abs(len(first) - len(last)) <= 4
    assert root.text(0) == original
    assert painted(3000) == original
    state.prefs["plugin"]["msr_omit_long_file_names"] = False
    assert painted(130) == original


def test_filename_preferences_default_cancel_apply_and_reset(workspace, qtbot, monkeypatch):
    from minflux_viewer.ui.settings.preferences_dialog import PreferencesDialog

    dialog, state = workspace
    monkeypatch.setattr(state, "save_prefs", lambda: None)
    prefs = PreferencesDialog(state)
    qtbot.addWidget(prefs)
    assert prefs._msr_omit_names.isChecked() and prefs._msr_omit_position.currentData() == "end"
    assert [prefs._msr_omit_position.itemData(i) for i in range(3)] == ["start", "end", "middle"]
    prefs._msr_omit_position.setCurrentIndex(2)
    prefs._msr_omit_names.setChecked(False)
    assert not prefs._msr_omit_position.isEnabled()
    prefs.reject()
    assert state.prefs["plugin"]["msr_omit_long_file_names"]
    prefs = PreferencesDialog(state)
    qtbot.addWidget(prefs)
    prefs._msr_omit_position.setCurrentIndex(2)
    prefs._msr_omit_names.setChecked(False)
    prefs._accept()
    assert state.prefs["plugin"]["msr_file_name_omit_position"] == "middle"
    assert not state.prefs["plugin"]["msr_omit_long_file_names"]
    prefs = PreferencesDialog(state)
    qtbot.addWidget(prefs)
    prefs._page_list.setCurrentRow(prefs._page_list.count() - 1)
    prefs._reset_current_tab()
    assert prefs._msr_omit_names.isChecked() and prefs._msr_omit_position.currentData() == "end"
    prefs._accept()
    assert state.prefs["plugin"]["msr_omit_long_file_names"]


def test_preferences_broadcast_refreshes_existing_readers(workspace, monkeypatch):
    from minflux_viewer.ui.controllers.menu_controller import _refresh_plot_preferences

    dialog, _state = workspace
    repaints = []
    monkeypatch.setattr(dialog.tree.viewport(), "update", lambda: repaints.append(True))
    owner = SimpleNamespace(**{key: {} for key in ("_render_windows", "_scatter_windows", "_tracking_windows",
                                                  "_msd_windows", "_histogram_windows", "_attr_windows")},
                            _plugin_msr_reader_dialogs=[dialog])
    _refresh_plot_preferences(owner)
    assert repaints == [True]
