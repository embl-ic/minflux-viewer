"""File-root ordering and source context for the Reader's native parsed tree."""
from __future__ import annotations

import copy
from pathlib import Path

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QMenu,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
)

from minflux_viewer.msr.entry_identity import dataset_items, entry_selection, entry_title
from minflux_viewer.ui.common.qt_lifecycle import qobject_alive

from .tree_presentation import FileBandTree


def elided_file_name(text, metrics, width, position):
    """Fit a display label without changing the source name or tree item text."""
    modes = {"start": Qt.TextElideMode.ElideLeft, "end": Qt.TextElideMode.ElideRight,
             "middle": Qt.TextElideMode.ElideMiddle}
    if metrics.horizontalAdvance(text) <= width:
        return text
    suffix = Path(text).suffix
    if position == "end" and suffix.lower() in {".msr", ".obf"}:
        available = width - metrics.horizontalAdvance(suffix)
        if available >= metrics.horizontalAdvance("…"):
            return metrics.elidedText(text[:-len(suffix)], Qt.TextElideMode.ElideRight, available) + suffix
    return metrics.elidedText(text, modes.get(position, Qt.TextElideMode.ElideRight), max(0, width))


class _FileNameDelegate(QStyledItemDelegate):
    def __init__(self, tree, preferences):
        super().__init__(tree)
        self._preferences = preferences

    def paint(self, painter, option, index):
        if index.column() != 0 or index.parent().isValid():
            return super().paint(painter, option, index)
        settings = self._preferences()
        styled = QStyleOptionViewItem(option)
        self.initStyleOption(styled, index)
        widget = option.widget or self.parent()
        style = widget.style()
        if settings.get("msr_omit_long_file_names", True):
            rect = style.subElementRect(QStyle.SubElement.SE_ItemViewItemText, styled, widget)
            styled.text = elided_file_name(styled.text, styled.fontMetrics, rect.width(),
                                          settings.get("msr_file_name_omit_position", "end"))
        styled.textElideMode = Qt.TextElideMode.ElideNone
        style.drawControl(QStyle.ControlElement.CE_ItemViewItem, styled, painter, widget)


class ParsedTree(FileBandTree):
    roots_moved = pyqtSignal()
    paths_dropped = pyqtSignal(list)

    def __init__(self):
        super().__init__()
        self.setDragDropMode(QAbstractItemView.DragDropMode.DragDrop)
        self.setDefaultDropAction(Qt.DropAction.MoveAction)

    def file_band(self, index):
        while index.parent().isValid():
            index = index.parent()
        return index.row()

    def dragEnterEvent(self, event):
        if event.source() is not self and event.mimeData().hasUrls():
            event.setDropAction(Qt.DropAction.CopyAction)
            event.accept()
        else:
            super().dragEnterEvent(event)

    def dragMoveEvent(self, event):
        if event.source() is not self and event.mimeData().hasUrls():
            event.setDropAction(Qt.DropAction.CopyAction)
            event.accept()
        else:
            super().dragMoveEvent(event)

    def startDrag(self, actions):
        if self.selectedItems() and all(item.parent() is None for item in self.selectedItems()):
            super().startDrag(actions)

    def move_roots(self, roots, position):
        """Move selected top-level views as a stable block to a pre-removal index."""
        ordered = [self.topLevelItem(i) for i in range(self.topLevelItemCount())]
        moving = [item for item in ordered if item in roots]
        position -= sum(ordered.index(item) < position for item in moving)
        self.blockSignals(True)
        for item in moving:
            self.takeTopLevelItem(self.indexOfTopLevelItem(item))
        for offset, item in enumerate(moving):
            self.insertTopLevelItem(position + offset, item)
            item.setSelected(True)
        self.blockSignals(False)
        self.roots_moved.emit()

    def dropEvent(self, event):
        if event.source() is not self:
            paths = [url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()]
            if paths:
                self.paths_dropped.emit(paths)
                event.setDropAction(Qt.DropAction.CopyAction)
                event.accept()
            else:
                event.ignore()
            return
        roots = self.selectedItems()
        if not roots or any(item.parent() is not None for item in roots):
            event.ignore()
            return
        target = self.itemAt(event.position().toPoint())
        while target is not None and target.parent() is not None:
            target = target.parent()
        position = self.topLevelItemCount()
        if target is not None:
            position = self.indexOfTopLevelItem(target)
            if event.position().y() > self.visualItemRect(target).center().y():
                position += 1
        self.move_roots(roots, position)
        event.acceptProposedAction()


class ParsedRoots:
    """Views share source arrays and source-scoped choices; no raw-data copying."""

    def refresh_preferences(self):
        self.tree.viewport().update()

    def _make_parsed_tree(self):
        tree = ParsedTree()
        tree.currentItemChanged.connect(self._parsed_current_changed)
        tree.roots_moved.connect(self._refresh_parsed_indices)
        tree.header().sectionDoubleClicked.connect(self._toggle_all_roots)
        tree.header().setToolTip("Double-click Path / Info to fold all files or restore their expansion.")
        tree.setItemDelegate(_FileNameDelegate(tree, lambda: getattr(self._state, "prefs", {}).get("plugin", {})))
        self._folded_expansions = {}
        return tree

    def _refresh_parsed_indices(self):
        for index in range(self.tree.topLevelItemCount()):
            self.tree.topLevelItem(index).setText(4, str(index + 1))
        self.tree.viewport().update()

    def _show_context_menu(self, pos):
        if self.tree.itemAt(pos) is not None:
            return super()._show_context_menu(pos)
        menu = QMenu(self)
        actions = {menu.addAction("Expand all"): self._expand_all_roots,
                   menu.addAction("Fold all"): self._fold_all_roots,
                   menu.addAction("Remove all"): self._remove_all_roots}
        for action in actions:
            action.setEnabled(bool(self.tree.topLevelItemCount()))
        chosen = menu.exec(self.tree.viewport().mapToGlobal(pos))
        if chosen in actions:
            actions[chosen]()

    def _descendants(self, root):
        pending = [(root.child(i), (i,)) for i in range(root.childCount())]
        while pending:
            item, path = pending.pop()
            yield item, path
            pending.extend((item.child(i), (*path, i)) for i in range(item.childCount()))

    def _fold_all_roots(self):
        for index in range(self.tree.topLevelItemCount()):
            root = self.tree.topLevelItem(index)
            key = self._item_id(root)
            if root.isExpanded() or key not in self._folded_expansions:
                self._folded_expansions[key] = {path for item, path in self._descendants(root) if item.isExpanded()}
        self.tree.collapseAll()

    def _expand_all_roots(self):
        for index in range(self.tree.topLevelItemCount()):
            root = self.tree.topLevelItem(index)
            saved = self._folded_expansions.pop(self._item_id(root), None)
            root.setExpanded(True)
            if saved is not None:
                for item, path in self._descendants(root):
                    item.setExpanded(path in saved)

    def _toggle_all_roots(self, section):
        if section == 0:
            if any(self.tree.topLevelItem(i).isExpanded() for i in range(self.tree.topLevelItemCount())):
                self._fold_all_roots()
            else:
                self._expand_all_roots()

    def _remove_all_roots(self):
        self.tree.clearSelection()
        for index in range(self.tree.topLevelItemCount()):
            self.tree.topLevelItem(index).setSelected(True)
        self._remove_parsed_roots()
        for window in list(self._plot_windows):
            if qobject_alive(window):
                window.close()
        self._plot_windows.clear()
        self._active_plot_window = None
        windows = [window for window in getattr(self, "_modeless_windows", []) if qobject_alive(window)]
        self._modeless_windows = windows
        for window in list(windows):
            if not window.property("keep_after_parsed_clear"):
                window.close()

    def _reset_parse_state(self):
        self._building_roots = True
        try:
            super()._reset_parse_state()
            self._root_sources.clear()
            self._parsed_sources.clear()
            self._folded_expansions.clear()
        finally:
            self._building_roots = False

    def _build_tree_from_result(self, result):
        self._building_roots = True
        try:
            super()._build_tree_from_result(result)
            root = self.tree.topLevelItem(self.tree.topLevelItemCount() - 1)
            path = str(result.get("msr") or self._current_path)
            self._root_sources[self._item_id(root)] = path
            self._parsed_sources[path] = result
            root.setToolTip(0, path + "\nDuplicate views share this source's working corrections and export choices.")
            if self.tree.topLevelItemCount() > 1 or self._fold_new_roots:
                root.setExpanded(False)
            self._refresh_parsed_indices()
            return root
        finally:
            self._building_roots = False

    def _file_root(self, item):
        while item is not None and item.parent() is not None:
            item = item.parent()
        return item

    def _root_path(self, item):
        root = self._file_root(item)
        return self._root_sources.get(self._item_id(root)) if root is not None else None

    def _parsed_current_changed(self, current, previous=None):
        if self._building_roots or current is None:
            return
        path = self._root_path(current)
        if path and path != self._current_path:
            self._activate_parsed_source(path)

    def _activate_parsed_source(self, path):
        self._stash()
        retained = []
        for dialog in list(self._child_dialogs):
            if dialog is getattr(self, "_mbm_workspace", None) and qobject_alive(dialog):
                retained.append(dialog)
            else:
                dialog.close()
        self._child_dialogs[:] = retained
        self._current_path = path
        self._store_parse_result(self._parsed_sources[path])
        saved = self._source_state.get(path, {})
        self._loaded_revision = saved.get("revision") or self.parsed.get("source_revision")
        self.field_selection = {key: copy.deepcopy(entry_selection(self.parsed, key, entry, saved.get("fields", {})))
                                for key, entry in dataset_items(self.parsed)} if saved.get("fields") else {}
        if saved.get("image_names") is not None:
            self.image_field_selection = {int(image["raw_index"]) for image in self.parsed.get("image_series") or []
                                          if image["name"] in saved["image_names"]}
        else:
            self.image_field_selection = None if saved.get("images") is None else set(saved["images"])
        self.sequence_selection = copy.deepcopy(saved.get("sequences", {}))
        self._bead_unchecked_gris = None if saved.get("beads") is None else set(saved["beads"])
        self.input_path_edit.setText(path)
        self.viewing.setText(f"Viewing: {path}")
        self.viewing.setToolTip(path)
        self.open_target.clear()
        self.open_target.addItem("All datasets in this file", None)
        for key, entry in dataset_items(self.parsed):
            self.open_target.addItem(entry_title(self.parsed, key, entry), key)
        self._fill_export_tree()
        self._start_export_estimate()

    def _selected_source_entries(self):
        """Return source, key, entry triples; selecting a file means all its datasets."""
        items = self.tree.selectedItems()
        if not items:
            return [(self._current_path, key, entry) for key, entry in dataset_items(self.parsed)]
        result, seen = [], set()
        for item in items:
            path = self._root_path(item)
            parsed = self._parsed_sources.get(path)
            if parsed is None:
                continue
            dataset = self._dataset_item_of(item)
            key = self.datasetnode_info.get(self._item_id(dataset), {}).get("key") if dataset is not None else None
            for entry_key, entry in dataset_items(parsed):
                if key is not None and entry_key != key:
                    continue
                if (path, entry_key) not in seen:
                    seen.add((path, entry_key))
                    result.append((path, entry_key, entry))
        return result

    def _selected_file_paths(self):
        paths = list(dict.fromkeys(self._root_path(item) for item in self.tree.selectedItems()))
        return [path for path in paths if path] or ([self._current_path] if self._current_path else [])

    def _bind_single_selected_source(self):
        paths = self._selected_file_paths()
        if len(paths) == 1 and paths[0] != self._current_path:
            self._activate_parsed_source(paths[0])

    def _selected_roots(self):
        return [self.tree.topLevelItem(i) for i in range(self.tree.topLevelItemCount())
                if self.tree.topLevelItem(i).isSelected()
                and self._root_path(self.tree.topLevelItem(i))]

    def _root_management_actions(self, menu, item):
        if item.parent() is not None or not self._root_path(item):
            return {}
        menu.addSeparator()
        actions = {menu.addAction("Open file location"): self._open_parsed_locations,
                   menu.addAction("Remove"): self._remove_parsed_roots,
                   menu.addAction("Duplicate"): self._duplicate_parsed_roots}
        move = menu.addMenu("Move")
        for title, direction in (("to Top", "top"), ("Up", "up"), ("Down", "down"), ("to Bottom", "bottom")):
            actions[move.addAction(title)] = lambda d=direction: self._move_parsed_roots(d)
        return actions

    def _open_parsed_locations(self):
        paths = dict.fromkeys(self._root_path(root) for root in self._selected_roots())
        for path in paths:
            self._reveal_source_path(path)

    def _move_parsed_roots(self, direction):
        roots = self._selected_roots()
        if not roots:
            return
        indices = [self.tree.indexOfTopLevelItem(item) for item in roots]
        position = {"top": 0, "up": max(0, min(indices) - 1),
                    "down": min(self.tree.topLevelItemCount(), max(indices) + 2),
                    "bottom": self.tree.topLevelItemCount()}[direction]
        self.tree.move_roots(roots, position)

    def _forget_root(self, root):
        self._folded_expansions.pop(self._item_id(root), None)
        pending = [root]
        while pending:
            item = pending.pop()
            pending.extend(item.child(i) for i in range(item.childCount()))
            for mapping in (self.nodeinfo, self.datasetnode_info, self.fullpath_by_item, self._root_sources):
                mapping.pop(self._item_id(item), None)
        self.tree.takeTopLevelItem(self.tree.indexOfTopLevelItem(root))

    def _remove_parsed_roots(self):
        self._stash()
        self._building_roots = True
        try:
            for root in self._selected_roots():
                self._forget_root(root)
            paths = set(self._root_sources.values())
            for path in list(self._parsed_sources):
                if path not in paths:
                    del self._parsed_sources[path]
        finally:
            self._building_roots = False
        if self._current_path not in self._parsed_sources:
            for dialog in list(self._child_dialogs):
                dialog.close()
            self._child_dialogs.clear()
            self._current_path = ""
            self._loaded_revision = None
            self._store_parse_result({})
            self.sequence_selection = {}
            self._bead_unchecked_gris = None
            self.input_path_edit.clear()
            self.viewing.setText("Viewing: no file selected")
            self.viewing.setToolTip("")
            self.open_target.clear()
            self.export_tree.clear()
        if self.tree.topLevelItemCount():
            self.tree.setCurrentItem(self.tree.topLevelItem(0))
        self._refresh_parsed_indices()

    def _duplicate_parsed_roots(self):
        roots = self._selected_roots()
        self.tree.clearSelection()
        for root in roots:
            path = self._root_path(root)
            duplicate = self._build_tree_from_result(self._parsed_sources[path])
            duplicate.setText(0, Path(path).name + " (duplicate view)")
            self.tree.move_roots([duplicate], self.tree.indexOfTopLevelItem(root) + 1)
            duplicate.setSelected(True)

    def _plot_label_for_path(self, item, path):
        label = super()._plot_label_for_path(item, path)
        source = self._root_path(item)
        return f"{Path(source).name} | {label}" if source else label
