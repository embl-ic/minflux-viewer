"""Horizontal per-dataset export choices, with source-scoped file tabs."""
from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from minflux_viewer.core.acquisition_sequence import sequences_from_mfx_attrs
from minflux_viewer.msr.conversion import native_metadata
from minflux_viewer.msr.entry_identity import dataset_items, entry_title

ROLE = Qt.ItemDataRole.UserRole
CHECK = Qt.CheckState.Checked


class ExportContents(QWidget):
    def __init__(self, sources, states, components, changed, parent=None):
        super().__init__(parent)
        self.trees = {}
        self.components = components
        layout = QVBoxLayout(self)
        note = QLabel("Top-row content switches apply to every file. Refine the enabled content below. "
                      "Metadata always preserves the complete source hierarchy; Preview and Open ignore these choices.")
        note.setWordWrap(True)
        layout.addWidget(note)
        tabs = self.tabs = QTabWidget()
        layout.addWidget(tabs)
        for path, parsed in sources.items():
            state = states.get(path, {})
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            page = QWidget()
            row = QHBoxLayout(page)
            trees = self.trees[path] = []
            images = list(parsed.get("image_series") or [])
            owners = {}
            for key, entry in dataset_items(parsed):
                if entry.get("did"):
                    owners.setdefault(entry["did"], []).append(key)
            for key, entry in dataset_items(parsed):
                tree = self._column(row, trees, entry_title(parsed, key, entry))
                node = QTreeWidgetItem(["Include dataset"])
                node.setData(0, ROLE, ("dataset", key))
                node.setCheckState(0, CHECK if state.get("fields", {}).get(key, {}).get("checked", True) else Qt.CheckState.Unchecked)
                tree.addTopLevelItem(node)
                for kind in ("mfx", "mbm"):
                    array = entry.get("_" + kind)
                    fields = list(getattr(getattr(array, "dtype", None), "names", ()) or ())
                    chosen = state.get("fields", {}).get(key, {}).get(kind)
                    group = self._group(node, kind + " fields", kind)
                    for field in fields:
                        child = self._choice(group, field, (kind, key, field), chosen is None or field in chosen)
                        if kind == "mfx" and field in {"loc", "itr", "vld"}:
                            child.setCheckState(0, CHECK)
                            child.setFlags(child.flags() & ~Qt.ItemFlag.ItemIsEnabled)
                            child.setToolTip(0, "Required for canonical MINFLUX exports.")
                associated = [image for image in images if owners.get(image.get("source_did")) == [key]]
                if associated:
                    self._images(node, associated, state.get("images"))
                sequences = sequences_from_mfx_attrs(native_metadata(entry).get("mfx", {}))
                if sequences:
                    group = self._group(node, "Acquisition sequences", "sequences")
                    selected = state.get("sequences", {}).get(key)
                    for number, sequence in enumerate(sequences, 1):
                        self._choice(group, sequence.label, ("sequence", key, number), selected is None or number in selected)
            parallel = [image for image in images if len(owners.get(image.get("source_did"), [])) != 1]
            if parallel:
                tree = self._column(row, trees, "File-level image series")
                node = QTreeWidgetItem(["Image series"])
                tree.addTopLevelItem(node)
                self._images(node, parallel, state.get("images"))
            if not trees:
                row.addWidget(QLabel("No datasets or image series. Metadata can still be exported."))
            for tree in trees:
                tree.expandAll()
                self._enable_groups(tree)
                tree.itemChanged.connect(lambda *_args, t=tree: self._changed(t, changed))
            scroll.setWidget(page)
            tabs.addTab(scroll, Path(path).name)
            tabs.setTabToolTip(tabs.count() - 1, path)

    def _column(self, row, trees, name):
        tree = QTreeWidget()
        tree.setHeaderLabels([name])
        tree.setMinimumWidth(255)
        tree.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        tree.headerItem().setToolTip(0, name)
        row.addWidget(tree)
        trees.append(tree)
        return tree

    def _group(self, node, title, kind):
        group = QTreeWidgetItem([title])
        group.setData(0, ROLE, ("group", kind))
        node.addChild(group)
        return group

    def _choice(self, group, title, data, checked):
        node = QTreeWidgetItem([title])
        node.setToolTip(0, title)
        node.setData(0, ROLE, data)
        node.setCheckState(0, CHECK if checked else Qt.CheckState.Unchecked)
        group.addChild(node)
        return node

    def _images(self, node, images, chosen):
        group = self._group(node, "Image series", "images")
        for image in images:
            raw = int(image["raw_index"])
            self._choice(group, image.get("name", str(raw)), ("image", raw), chosen is None or raw in chosen)

    def _enable_groups(self, tree):
        for index in range(tree.topLevelItemCount()):
            node = tree.topLevelItem(index)
            data = node.data(0, ROLE)
            included = not data or data[0] != "dataset" or node.checkState(0) == CHECK
            for number in range(node.childCount()):
                group = node.child(number)
                kind = group.data(0, ROLE)[1]
                group.setDisabled(not included or not self.components.get(kind, False))
                if not self.components.get(kind, False):
                    group.setToolTip(0, "Disabled by the top-row content switch. Your detailed choices are retained.")

    def _changed(self, tree, callback):
        tree.blockSignals(True)
        self._enable_groups(tree)
        tree.blockSignals(False)
        callback()

    def payload(self):
        result = {}
        for path, trees in self.trees.items():
            fields, images, sequences, image_count = {}, set(), {}, 0
            pending = [tree.topLevelItem(i) for tree in trees for i in range(tree.topLevelItemCount())]
            while pending:
                node = pending.pop()
                data = node.data(0, ROLE)
                if data:
                    kind, key, *name = data
                    checked = node.checkState(0) == CHECK
                    if kind == "dataset":
                        fields.setdefault(key, {})["checked"] = checked
                    elif kind in {"mfx", "mbm"}:
                        values = fields.setdefault(key, {}).setdefault(kind, [])
                        if checked:
                            values.append(name[0])
                    elif kind == "image":
                        image_count += 1
                        if checked:
                            images.add(key)
                    elif kind == "sequence":
                        values = sequences.setdefault(key, [])
                        if checked:
                            values.append(name[0])
                pending.extend(node.child(i) for i in range(node.childCount()))
            result[path] = dict(fields=fields, images=None if len(images) == image_count else sorted(images), sequences=sequences)
        return result
