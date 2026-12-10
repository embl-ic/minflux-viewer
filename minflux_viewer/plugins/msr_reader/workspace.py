"""Files-and-tasks MSR workspace; preview, viewer loading and conversion are independent."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
from PyQt6.QtCore import QMimeData, QSize, Qt, QTimer, QUrl
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListView,
    QMenu,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QToolButton,
    QTreeView,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from minflux_viewer.core.folder_policy import MSR_READER_BATCH, is_link, scan_folder
from minflux_viewer.msr.acquisition import build_datasets
from minflux_viewer.msr.conversion import COMPONENTS, ConversionJob, native_metadata
from minflux_viewer.msr.entry_identity import (
    dataset_items,
    entry_label,
    entry_selection,
    entry_title,
)
from minflux_viewer.ui.common.background_tasks import (
    BackgroundTask,
    BackgroundTaskCancelled,
    retire_background_tasks,
    shared_thread_pool,
)
from minflux_viewer.ui.common.msr_install import install_datasets
from minflux_viewer.ui.common.qt_lifecycle import gui_action, qobject_alive
from minflux_viewer.ui.widgets.text_select import enable_copyable_messages

from .json_view_dialog import JsonViewDialog
from .msr_reader_dialog import MsrReaderDialog
from .parsed_roots import ParsedRoots
from .tree_presentation import SOURCE_INDEX_ROLE, FileBandTree, index_column

ROLE = Qt.ItemDataRole.UserRole
CHECK = Qt.CheckState.Checked


def _button(text, callback, layout):
    button = QPushButton(text)
    button.clicked.connect(lambda _checked=False: callback())
    layout.addWidget(button)
    return button


class _TaskTabs(QTabWidget):
    """Give the active task its space without reserving inactive-tab height."""

    def minimumSizeHint(self):
        page = self.currentWidget()
        size = page.minimumSizeHint() if page is not None else QSize(0, 0)
        if page is not None:
            for label in page.findChildren(QLabel):
                if label.wordWrap():
                    extra = label.heightForWidth(max(1, self.width() - 32)) - label.minimumSizeHint().height()
                    size.setHeight(size.height() + max(0, extra))
        return size + QSize(8, self.tabBar().sizeHint().height() + 8)

    def sizeHint(self):
        return self.minimumSizeHint()


class _SourcesTree(FileBandTree):
    def __init__(self):
        super().__init__()
        self.setDragDropMode(QTreeWidget.DragDropMode.DragOnly)
        self.setDefaultDropAction(Qt.DropAction.CopyAction)

    def file_band(self, index):
        return index.siblingAtColumn(0).data(SOURCE_INDEX_ROLE)

    def mimeData(self, items):
        mime = QMimeData()
        paths = []
        for item in items:
            data = item.data(0, ROLE) or {}
            value = data.get("path") or data.get("folder") or data.get("directory")
            if value and value not in paths:
                paths.append(value)
        mime.setUrls([QUrl.fromLocalFile(path) for path in paths])
        return mime


class MsrWorkspaceDialog(ParsedRoots, MsrReaderDialog):
    def __init__(self, state=None, msr_path=None, parent=None, *, parsed=None,
                 parse_log=(), parse_error=None, focus_key=None):
        enable_copyable_messages()
        self._sources = {}
        self._folders = {}
        self._folder_recursive = {}
        self._source_state = {}
        self._parsed_sources = {}
        self._root_sources = {}
        self._building_roots = False
        self.sequence_selection = {}
        self._current_path = ""
        self._loaded_revision = None
        self._loading_revision = None
        self._scans = []
        self._scanning_folders = set()
        self._pending_parse_folders = set()
        self._parse_queue = []
        self._parse_closed = False
        self._reload_path = None
        self._fold_new_roots = False
        self._conversion_task = None
        self._conversion_status = None
        self._conversion_job = None
        self._conversion_plan = None
        self._preview_task = None
        self._confirmed_discard = None
        self._focus_key = focus_key
        self._initial = parsed
        self._initial_error = parse_error
        self._export_syncing = False
        self._keep_open_after_import = True
        super().__init__(state=state, parent=parent)
        self.resize(1220, 960)
        self.setMinimumSize(940, 720)
        self.setWindowTitle("MSR Reader & Converter")
        self.setAcceptDrops(True)
        for line in parse_log:
            self.log(str(line))
        if msr_path:
            self.add_paths([msr_path])
            item = self._sources.get(str(Path(msr_path).resolve()))
            if item is not None:
                self._parse_inputs([item])

    def _build_ui(self, settings):
        # Keep the existing parser/tree/array tools and their tested controls.
        super()._build_ui(settings)
        root = self.layout()
        self._legacy_items = []

        def detach(layout):
            while layout.count():
                item = layout.takeAt(0)
                self._legacy_items.append(item)
                if item.widget() is not None:
                    item.widget().hide()
                elif item.layout() is not None:
                    detach(item.layout())
        detach(root)
        self.mode_file.setChecked(True)
        split = self._source_split = QSplitter()
        root.addWidget(split, 1)
        left = QWidget()
        files = QVBoxLayout(left)
        add = QHBoxLayout()
        add_button = QPushButton("Add files / folders")
        add_menu = QMenu(add_button)
        add_menu.addAction("Files…", lambda _checked=False: self._browse_files())
        add_menu.addAction("Folders…", lambda _checked=False: self._browse_folder())
        add_button.setMenu(add_menu)
        add.addWidget(add_button)
        files.addLayout(add)
        self.sources_tree = _SourcesTree()
        self.sources_tree.setHeaderLabels(["Files / folders"])
        self.sources_tree.setSelectionMode(QTreeWidget.SelectionMode.ExtendedSelection)
        self.sources_tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.sources_tree.customContextMenuRequested.connect(self._source_menu)
        self.sources_tree.itemDoubleClicked.connect(self._source_double_clicked)
        self.sources_tree.itemSelectionChanged.connect(self._sync_recursion)
        self.tree.paths_dropped.connect(self._parse_dropped_paths)
        self.sources_tree.header().setStretchLastSection(False)
        self.sources_tree.header().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        index_column(self.sources_tree, 1)
        index_column(self.tree, 4)
        self.sources_tree.setTextElideMode(Qt.TextElideMode.ElideNone)
        files.addWidget(self.sources_tree, 1)
        hint = QLabel("Drop files or folders to append.\nDouble-click a file, choose Parse MSR file, or drag inputs to Parsed content to inspect.")
        hint.setWordWrap(True)
        files.addWidget(hint)
        reload_button = _button("Reload active parsed file…", self._reload, files)
        reload_button.setToolTip("Read the active parsed source again, replacing its cached views and remembered choices. "
                                 "You will be asked before discarding working corrections.")
        split.addWidget(left)
        right = QWidget()
        body = QVBoxLayout(right)
        self.viewing = QLineEdit("Viewing: no file selected")
        self.viewing.setReadOnly(True)
        self.viewing.setFrame(False)
        self.viewing.setMinimumWidth(0)
        self.viewing.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        heading = QHBoxLayout()
        self._source_toggle = QToolButton()
        self._source_toggle.setText("<")
        self._source_toggle.clicked.connect(self._toggle_sources)
        heading.addWidget(self._source_toggle)
        heading.addWidget(self.viewing, 1)
        body.addLayout(heading)
        auxiliary = QHBoxLayout()
        _button("View acquisition sequence…", self._view_sequence, auxiliary)
        _button("View mbm info…", self._view_mbm, auxiliary)
        _button("View image series…", self._view_images, auxiliary)
        body.addLayout(auxiliary)
        parsed_group = QGroupBox("Parsed content — inspect without loading a viewer dataset")
        parsed_layout = QVBoxLayout(parsed_group)
        self.tree.setParent(parsed_group)
        self.tree.show()
        parsed_layout.addWidget(self.tree)
        self._content_split = QSplitter(Qt.Orientation.Vertical)
        self._content_split.setChildrenCollapsible(False)
        self._content_split.setHandleWidth(7)
        self._content_split.addWidget(parsed_group)
        self._tools_panel = QWidget()
        tools_layout = QVBoxLayout(self._tools_panel)
        tools_layout.setContentsMargins(0, 0, 0, 0)
        self._content_split.addWidget(self._tools_panel)
        self._content_split.setStretchFactor(0, 1)
        self._content_split.setStretchFactor(1, 0)
        body.addWidget(self._content_split, 1)
        preview = QHBoxLayout()
        _button("Metadata…", self._ctx_show_metadata, preview)
        _button("Preview selected data…", self._preview, preview)
        _button("Localization scatter…", self._preview_localizations, preview)
        _button("Plot…", self._ctx_plot, preview)
        self._array_format = QComboBox()
        self._array_format.addItems(["npy", "csv", "json", "mat"])
        preview.addWidget(self._array_format)
        _button("Export selected arrays…", lambda: self._ctx_export(self._array_format.currentText()), preview)
        tools_layout.addLayout(preview)
        options = QHBoxLayout()
        options.addWidget(QLabel("Preview rows:"))
        for widget in (self.preview_rows_spin, self.preview_all_rows_check, self.plot_new_window_check):
            options.addWidget(widget)
            widget.show()
        options.addStretch()
        tools_layout.addLayout(options)
        iteration_options = QHBoxLayout()
        iteration_options.addWidget(QLabel("Preview / Plot MFX iteration:"))
        self._array_iteration = QComboBox()
        self._array_iteration.setToolTip("Applies to Preview selected data and Plot. Open and Export retain complete native arrays.")
        for label, value in (("Last actual iteration", "last"), ("First actual iteration", "first"),
                             ("All rows / native slots (raw)", "raw"), ("Specific ID", "specific")):
            self._array_iteration.addItem(label, value)
        self._array_iteration_id = QSpinBox()
        self._array_iteration_id.setRange(0, 2147483647)
        self._array_iteration_id.setEnabled(False)
        self._array_valid_only = QCheckBox("Valid localizations only")
        self._array_valid_only.setChecked(True)
        self._array_inspection_generation = 0
        def iteration_changed():
            self._array_inspection_generation += 1
            self._array_iteration_id.setEnabled(self._array_iteration.currentData() == "specific")
            self._array_valid_only.setEnabled(self._array_iteration.currentData() != "raw")
        self._array_iteration.currentIndexChanged.connect(iteration_changed)
        self._array_iteration_id.valueChanged.connect(iteration_changed)
        self._array_valid_only.toggled.connect(iteration_changed)
        for widget in (self._array_iteration, self._array_iteration_id, self._array_valid_only):
            iteration_options.addWidget(widget)
        iteration_options.addStretch()
        tools_layout.addLayout(iteration_options)
        bead_tools = QHBoxLayout()
        self._beads_drift_btn.hide()
        mapping_button = _button("Preview confocal mapping…", self._map_confocal_preview, bead_tools)
        mapping_button.setToolTip("Preview calibrated image signal on sampled localizations without opening a dataset. "
                                  "Use Open with alignment / image mapping… to attach signal to complete viewer data.")
        bead_tools.addStretch()
        tools_layout.addLayout(bead_tools)
        self.tasks = _TaskTabs()
        tools_layout.addWidget(self.tasks)
        open_page = QWidget()
        open_layout = QVBoxLayout(open_page)
        open_layout.addWidget(QLabel("Load complete datasets using the viewer's normal preferences."))
        self.open_target = QComboBox()
        self.open_target.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.open_target.setMinimumContentsLength(18)
        self.open_target.addItem("All datasets in this file", None)
        open_layout.addWidget(self.open_target)
        open_actions = QHBoxLayout()
        self._open_viewer_btn.setText("Open in MINFLUX viewer")
        self._open_viewer_btn.clicked.disconnect()
        self._open_viewer_btn.clicked.connect(lambda _checked=False: self._on_open_in_viewer())
        self._open_viewer_btn.show()
        open_actions.addWidget(self._open_viewer_btn)
        advanced_open = _button("Open with alignment / image mapping…", self._open_with_alignment, open_actions)
        advanced_open.setEnabled(self._state is not None)
        advanced_open.setToolTip("Choose a reference and MBM alignment for multiple datasets. Image mapping is offered "
                                 "when calibrated fluorescence images match acquisition ROI geometry. "
                                 "After opening, Dataset Manager also offers Map confocal signal…")
        open_layout.addLayout(open_actions)
        open_note = QLabel("Plain Open uses recorded coordinates. Open with alignment / image mapping… "
                           "chooses MBM registration and optional image-intensity attributes. "
                           "These operations affect viewer datasets, not Reader conversion outputs. "
                           "Image mapping is offered only for suitable calibrated images matching acquisition ROIs.")
        open_note.setWordWrap(True)
        open_layout.addWidget(open_note)
        self.tasks.addTab(open_page, "Open in viewer")
        export_page = QWidget()
        export_layout = QVBoxLayout(export_page)
        scope = QHBoxLayout()
        scope.addWidget(QLabel("Export scope:"))
        self.export_scope = QComboBox()
        self.export_scope.addItems(["Current file", "Selected files / folders", "All files / folders"])
        scope.addWidget(self.export_scope)
        self.recursive_check.setText("Include subfolders")
        self.recursive_check.show()
        self.recursive_check.setEnabled(True)
        self.recursive_check.toggled.connect(self._recursion_changed)
        self.recursive_check.setToolTip("Folder traversal for the selected folder input(s). Explicit file inputs remain eligible.")
        scope.addWidget(self.recursive_check)
        scope.addStretch()
        export_layout.addLayout(scope)
        self.component_checks = {}
        components = QHBoxLayout()
        for name in COMPONENTS:
            check = QCheckBox({"mfx": "MINFLUX data", "search": "Search arrays"}.get(name, name))
            check.setChecked(True)
            check.toggled.connect(self._start_export_estimate)
            self.component_checks[name] = check
            check.setToolTip({
                "mfx": "MINFLUX localization records and their selected fields, written in the chosen numeric format(s).",
                "mbm": "Beam-monitoring bead points and bead-name/used-bead metadata. Available with one bead too.",
                "sequences": "Recorded acquisition sequences, one native JSON document per selected sequence/thread.",
                "images": "All selected image series, preserving pixels, calibration and source metadata as OME-TIFF (embedded for a Zarr dataset/project).",
                "metadata": "Additional readable JSON files for native file/dataset/group attributes: acquisition settings, ROI definitions and source provenance, plus an output manifest. Self-contained Zarr also retains native attributes inside the store.",
                "search": "Preserve the instrument's native search-grid arrays (grd/search*), separate from final MINFLUX localizations. This is not a find/filter function. Writes additional .npy companion files, retaining array shapes and field types, independently of the MINFLUX/MBM format choices below. Search attributes are included with Metadata; supported search content also remains inside self-contained Zarr exports.",
            }[name])
            components.addWidget(check)
        export_layout.addLayout(components)
        self._export_fields_dialog = QDialog(self)
        self._export_fields_dialog.setWindowTitle("Datasets / Fields included…")
        self._export_fields_dialog.resize(1100, 650)
        field_layout = QVBoxLayout(self._export_fields_dialog)
        self.export_tree = QTreeWidget()
        self.export_tree.setHeaderHidden(True)
        self.export_tree.setTextElideMode(Qt.TextElideMode.ElideLeft)
        self.export_tree.itemChanged.connect(self._capture_fields)
        field_layout.addWidget(self.export_tree, 1)
        _button("All fields / images", self._reset_export_contents, field_layout)
        field_buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        field_buttons.accepted.connect(self._export_fields_dialog.accept)
        field_buttons.rejected.connect(self._export_fields_dialog.reject)
        field_layout.addWidget(field_buttons)
        field_actions = QHBoxLayout()
        contents_button = _button("Datasets / Fields included…", self._edit_export_contents, field_actions)
        contents_button.setToolTip("Choose datasets, MINFLUX/MBM fields, image series and sequences for export. Preview and Open are unaffected.")
        _button("Apply choices to export scope…", self._apply_to_checked, field_actions)
        self.continue_errors = QCheckBox("Continue after file errors")
        self.continue_errors.setChecked(True)
        field_actions.addWidget(self.continue_errors)
        export_layout.addLayout(field_actions)
        export_layout.addWidget(QLabel("MINFLUX / MBM output formats:"))
        formats = QGridLayout()
        for index, widget in enumerate((self.fmt_zarr, self.fmt_mat, self.fmt_npy, self.fmt_json, self.fmt_csv)):
            formats.addWidget(widget, index // 3, index % 3)
            widget.show()
        export_layout.addLayout(formats)
        companions = QLabel("Additional files: sequences and metadata → JSON; images → OME-TIFF; search arrays → NPY. "
                            "Zarr also embeds supported source content.")
        companions.setWordWrap(True)
        export_layout.addWidget(companions)
        export_layout.addLayout(self._browse_row("Output:", self.out_dir_edit, self.browse_out))
        self.out_dir_edit.show()
        policy = QHBoxLayout()
        for widget in (self.reproduce_tree_check, self.conflict_label, self.conflict_combo):
            widget.show()
            widget.setEnabled(True)
            policy.addWidget(widget)
        self.conflict_combo.addItem("error", "error")
        export_layout.addLayout(policy)
        self._export_size_label.show()
        export_layout.addWidget(self._export_size_label)
        actions = QHBoxLayout()
        _button("Preview output paths…", self._preview_paths, actions)
        _button("Copy Python", self._copy_python, actions)
        _button("Export / Convert", self._convert, actions)
        export_layout.addLayout(actions)
        self.tasks.addTab(export_page, "Export / Convert")
        self.tasks.currentChanged.connect(self._fit_content_space)
        split.addWidget(right)
        split.setSizes([280, 920])
        self._source_width = 280
        split.splitterMoved.connect(self._sync_source_toggle)
        self._sync_source_toggle()
        QTimer.singleShot(0, self._fit_content_space)
        self._progress_row.show()
        root.addWidget(self._progress_row)
        self._cancel_batch_btn.clicked.disconnect()
        self._cancel_batch_btn.clicked.connect(self._stop_conversion)
        self._progress_row.hide()
        self._status = QLabel("Ready. Preview and export do not add datasets to the MINFLUX viewer.")
        self._status.setWordWrap(True)
        self._status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        root.addWidget(self._status)
        close = QHBoxLayout()
        close.addStretch()
        _button("Close", self.close, close)
        root.addLayout(close)
        self.image_field_selection = None
        self._sync_recursion()

    def _fit_content_space(self, _index=0):
        self.tasks.updateGeometry()
        self._tools_panel.layout().activate()
        lower = self._tools_panel.minimumSizeHint().height()
        self._content_split.setSizes([max(150, self._content_split.height() - lower), lower])

    def _sync_source_toggle(self, *_args):
        collapsed = self._source_split.sizes()[0] == 0
        self._source_toggle.setText(">" if collapsed else "<")
        self._source_toggle.setToolTip("Show files / folders" if collapsed else "Hide files / folders")

    def _toggle_sources(self, _checked=False):
        sizes = self._source_split.sizes()
        total = sum(sizes)
        if sizes[0]:
            self._source_width = sizes[0]
            self._source_split.setSizes([0, total])
        else:
            width = min(self._source_width, max(180, total // 2))
            self._source_split.setSizes([width, max(1, total - width)])
        self._sync_source_toggle()

    def _browse_files(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Add MSR files", self._last_input_dir,
                                               "Imspector files (*.msr *.obf)")
        self.add_paths(paths)

    def _browse_folder(self):
        dialog = QFileDialog(self, "Add MSR folders", self._last_input_dir)
        dialog.setOption(QFileDialog.Option.DontUseNativeDialog, True)
        dialog.setFileMode(QFileDialog.FileMode.Directory)
        dialog.setOption(QFileDialog.Option.ShowDirsOnly, True)
        for view_type, name in ((QListView, "listView"), (QTreeView, "treeView")):
            view = dialog.findChild(view_type, name)
            if view is not None:
                view.setSelectionMode(QTreeWidget.SelectionMode.ExtendedSelection)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.add_paths(dialog.selectedFiles())

    @gui_action("Add MSR inputs")
    def add_paths(self, paths):
        skipped = []
        for value in paths:
            path = Path(value).absolute()
            if is_link(path):
                skipped.append(str(path))
                continue
            path = path.resolve()
            if path.is_dir():
                if any(Path(key) == path for key in self._folders):
                    continue
                node = QTreeWidgetItem([path.name, ""])
                node.setFlags(node.flags() & ~Qt.ItemFlag.ItemIsUserCheckable)
                node.setToolTip(0, str(path))
                node.setData(0, ROLE, {"folder": str(path)})
                self.sources_tree.addTopLevelItem(node)
                self._folders[str(path)] = node
                self._folder_recursive[str(path)] = False
                self._scanning_folders.add(str(path))
                task = BackgroundTask(lambda report, p=path: scan_folder(p, MSR_READER_BATCH, depth=None),
                                      description=f"Find MSR files in {path.name}")
                task.signals.done.connect(lambda scan, p=path: self._folder_scanned(p, scan))
                task.signals.failed.connect(lambda error, p=path: self._folder_scan_failed(p, error))
                self._scans.append(task)
                shared_thread_pool("msr-work").start(task)
            elif path.suffix.lower() in {".msr", ".obf"} and path.is_file():
                self._add_source(path)
            else:
                skipped.append(str(path))
        if skipped:
            message = "Skipped unsupported or unavailable inputs: " + ", ".join(skipped)
            self.log(message)
            self._status.setText(message)
        self._refresh_source_indices()

    def _refresh_source_indices(self):
        number = 0

        def visit(item):
            nonlocal number
            data = item.data(0, ROLE) or {}
            item.setData(0, SOURCE_INDEX_ROLE, None)
            if data.get("path"):
                item.setData(0, SOURCE_INDEX_ROLE, number)
                number += 1
                item.setText(1, str(number))
                return number, number
            first = number + 1
            for index in range(item.childCount()):
                visit(item.child(index))
            if number >= first:
                item.setText(1, str(first) if first == number else f"{first}–{number}")
            elif data.get("scan_failed"):
                item.setText(1, "?")
            elif data.get("folder") and not data.get("scan_complete"):
                item.setText(1, "…")
            else:
                item.setText(1, "—")
            return first, number

        for index in range(self.sources_tree.topLevelItemCount()):
            visit(self.sources_tree.topLevelItem(index))
        self.sources_tree.viewport().update()

    def _add_source(self, path, parent=None, folder=None):
        path = Path(path).resolve()
        key = next((key for key in self._sources if Path(key) == path), str(path))
        if key in self._sources:
            if folder is None:
                data = self._sources[key].data(0, ROLE)
                data["explicit"] = True
                self._sources[key].setData(0, ROLE, data)
            return self._sources[key]
        item = QTreeWidgetItem([path.name, ""])
        item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsUserCheckable)
        item.setToolTip(0, key)
        item.setData(0, ROLE, {"path": key, "folder_root": str(folder) if folder else None,
                               "explicit": folder is None})
        (parent.addChild if parent is not None else self.sources_tree.addTopLevelItem)(item)
        self._sources[key] = item
        return item

    def _folder_scanned(self, path, scan):
        self._scanning_folders.discard(str(path))
        node = self._folders.get(str(path))
        if node is None:
            return
        if scan.truncated:
            self._pending_parse_folders.discard(str(path))
            self._folder_scan_failed(path, f"Folder entry limit exceeded: {path}")
            return
        directories = {path: node}
        for source in scan.files:
            parent = path
            for part in source.relative_to(path).parts[:-1]:
                child = parent / part
                if child not in directories:
                    sub = QTreeWidgetItem([part, ""])
                    sub.setFlags(sub.flags() & ~Qt.ItemFlag.ItemIsUserCheckable)
                    sub.setData(0, ROLE, {"directory": str(child), "folder_root": str(path)})
                    directories[parent].addChild(sub)
                    directories[child] = sub
                parent = child
            self._add_source(source, directories[parent], path)
        node.setExpanded(True)
        data = node.data(0, ROLE)
        data["scan_complete"] = True
        node.setData(0, ROLE, data)
        self._refresh_source_indices()
        self._status.setText(f"{path.name}: {len(scan.files)} MSR file(s). " + "; ".join(scan.skipped_summary()))
        if str(path) in self._pending_parse_folders:
            self._pending_parse_folders.discard(str(path))
            self._parse_inputs([node])

    def _folder_scan_failed(self, path, error):
        self._scanning_folders.discard(str(path))
        self._pending_parse_folders.discard(str(path))
        node = self._folders.get(str(path))
        if node is not None:
            data = node.data(0, ROLE) or {}
            data["scan_failed"] = True
            node.setData(0, ROLE, data)
            self._refresh_source_indices()
        self._error(error)

    def _source_double_clicked(self, item, _column=0):
        if (item.data(0, ROLE) or {}).get("path"):
            self._parse_inputs([item])

    def _parse_dropped_paths(self, paths):
        items = []
        for value in paths:
            path = str(Path(value).resolve())
            item = self._sources.get(path) or self._folders.get(path)
            if item is None:
                pending = [self.sources_tree.topLevelItem(i) for i in range(self.sources_tree.topLevelItemCount())]
                while pending:
                    candidate = pending.pop()
                    if (candidate.data(0, ROLE) or {}).get("directory") == path:
                        item = candidate
                        break
                    pending.extend(candidate.child(i) for i in range(candidate.childCount()))
            if item is None:
                self.add_paths([path])
                item = self._sources.get(path) or self._folders.get(path)
            if item is not None:
                items.append(item)
        self._parse_inputs(items)

    @gui_action("Parse MSR inputs")
    def _parse_inputs(self, items=None):
        if self._parse_closed:
            return
        selected = list(self.sources_tree.selectedItems() if items is None else items)
        paths = []
        for item in selected:
            data = item.data(0, ROLE) or {}
            folder = data.get("folder")
            if folder in self._scanning_folders:
                self._pending_parse_folders.add(folder)
                continue
            if folder and not data.get("scan_complete"):
                self._error(f"Folder inventory unavailable; remove and add this folder again: {folder}")
                continue
            directory = folder or data.get("directory")
            if directory:
                paths.extend(path for path in self._sources if Path(path).is_relative_to(directory))
            if data.get("path"):
                paths.append(data["path"])
        requested = set(paths) | set(self._parse_queue)
        if self._worker is not None:
            requested.add(self._current_path)
        if len(selected) > 1 or len(requested) > 1:
            self._fold_new_roots = True
        for path in dict.fromkeys(paths):
            if path not in self._parse_queue and not (self._worker is not None and path == self._current_path):
                self._parse_queue.append(path)
        self._parse_next()

    @gui_action("Parse next MSR input")
    def _parse_next(self):
        if self._parse_closed or self._worker is not None:
            return
        if any(task is not None for task in (self._conversion_task, self._viewer_open_task, self._preview_task)):
            if self._parse_queue:
                QTimer.singleShot(100, self._parse_next)
            return
        if self._parse_queue:
            path = self._parse_queue.pop(0)
            item = self._sources.get(path)
            if item is not None:
                try:
                    self._parse_source(item)
                finally:
                    if self._worker is None:
                        QTimer.singleShot(0, self._parse_next)
            else:
                QTimer.singleShot(0, self._parse_next)
        elif not self._pending_parse_folders:
            self._fold_new_roots = False

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        self.add_paths([url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()])
        event.acceptProposedAction()

    def _stash(self):
        if not self._current_path or not self.parsed:
            return
        self._source_state[self._current_path] = {
            "fields": copy.deepcopy(self.field_selection),
            "images": None if self.image_field_selection is None else sorted(self.image_field_selection),
            "beads": None if self._bead_unchecked_gris is None else sorted(self._bead_unchecked_gris),
            "sequences": copy.deepcopy(self.sequence_selection),
            "revision": self._loaded_revision,
            "corrections": {key: copy.deepcopy(entry["drift_correction"])
                            for key, entry in dataset_items(self.parsed) if entry.get("drift_correction")},
        }

    @gui_action("Inspect MSR file")
    def _parse_source(self, current):
        if current is None:
            return
        data = current.data(0, ROLE) or {}
        path = data.get("path")
        if not path or (path == self._current_path and path in self._parsed_sources):
            return
        stat = Path(path).stat()
        revision = [stat.st_size, stat.st_mtime_ns]
        saved = self._source_state.get(path, {})
        if saved.get("corrections") and saved.get("revision") != revision:
            if QMessageBox.question(
                    self, "Changed MSR source", "This source changed since its working correction was made.\n"
                    "Discard that source's old correction recipe and inspect the new file?",
                    QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
                    QMessageBox.StandardButton.Cancel) != QMessageBox.StandardButton.Discard:
                return
            self._source_state.pop(path)
        self._stash()
        if path in self._parsed_sources and list(self._parsed_sources[path].get("source_revision") or []) == revision:
            self._activate_parsed_source(path)
            roots = [self.tree.topLevelItem(i) for i in range(self.tree.topLevelItemCount())]
            root = next(root for root in roots if self._root_path(root) == path)
            self.tree.setCurrentItem(root)
            return
        self._building_roots = True
        try:
            for root in [self.tree.topLevelItem(i) for i in range(self.tree.topLevelItemCount())]:
                if self._root_path(root) == path:
                    self._forget_root(root)
            self._parsed_sources.pop(path, None)
        finally:
            self._building_roots = False
        for dialog in list(self._child_dialogs):
            dialog.close()
        self._child_dialogs.clear()
        self._current_path = path
        self._loading_revision = revision
        self.input_path_edit.setText(path)
        self._last_input_dir = str(Path(path).parent)
        self.viewing.setText(f"Viewing: {path}")
        self.viewing.setToolTip(path)
        self.sources_tree.setEnabled(False)
        self.tasks.setEnabled(False)
        self.tree.setEnabled(False)
        if self._initial is not None:
            parsed, self._initial = self._initial, None
            self._on_parse_done(parsed)
        elif self._initial_error is not None:
            error, self._initial_error = self._initial_error, None
            self._on_parse_failed(error)
        else:
            self._start_parse_worker(path, self._temp_dir())

    @gui_action("Restore source working state")
    def _on_parse_done(self, result):
        from minflux_viewer.msr.mbm_drift import apply_correction

        reload_revision = None
        if self._reload_path is not None:
            try:
                stat = Path(self._reload_path).stat()
                reload_revision = [stat.st_size, stat.st_mtime_ns]
                if (reload_revision != self._loading_revision
                        or list(result.get("source_revision") or reload_revision) != reload_revision):
                    raise ValueError("Source changed while being read")
            except (OSError, ValueError) as error:
                self._on_parse_failed(str(error))
                return
            path, self._reload_path = self._reload_path, None
            self._source_state.pop(path, None)
            self._building_roots = True
            try:
                for root in [self.tree.topLevelItem(i) for i in range(self.tree.topLevelItemCount())]:
                    if self._root_path(root) == path:
                        self._forget_root(root)
                self._parsed_sources.pop(path, None)
            finally:
                self._building_roots = False
        QTimer.singleShot(0, self._parse_next)
        super()._on_parse_done(result)
        self.sequence_selection = {}
        self.sources_tree.setEnabled(True)
        self.tasks.setEnabled(True)
        self.tree.setEnabled(True)
        if reload_revision is None:
            stat = Path(self._current_path).stat()
            current_revision = [stat.st_size, stat.st_mtime_ns]
        else:
            current_revision = reload_revision
        self._loaded_revision = list(result.get("source_revision") or current_revision)
        if self._loading_revision != self._loaded_revision or current_revision != self._loaded_revision:
            self._reset_parse_state()
            raise ValueError("Source changed while being read; reload before using it.")
        saved = self._source_state.get(self._current_path)
        if saved:
            stat = Path(self._current_path).stat()
            if saved.get("revision") is not None and saved["revision"] != [stat.st_size, stat.st_mtime_ns]:
                self.log("[reader] source changed; previous selections and correction recipes were not applied.")
                self._source_state.pop(self._current_path)
            else:
                for key, entry in dataset_items(self.parsed):
                    recipe = saved.get("corrections", {}).get(key)
                    if recipe:
                        apply_correction(entry["_mfx"], entry["_mbm"], **recipe)
                        entry["drift_correction"] = copy.deepcopy(recipe)
                self.field_selection = {
                    key: copy.deepcopy(entry_selection(self.parsed, key, entry, saved.get("fields", {})))
                    for key, entry in dataset_items(self.parsed)}
                names = saved.get("image_names")
                if "image_names" in saved and names is not None:
                    self.image_field_selection = {int(series["raw_index"]) for series in self._gather_image_series_for_dialog()
                                                  if series["name"] in names}
                else:
                    self.image_field_selection = None if saved.get("images") is None else set(saved["images"])
                self._bead_unchecked_gris = None if saved.get("beads") is None else set(saved["beads"])
                self.sequence_selection = copy.deepcopy(saved.get("sequences", {}))
        else:
            self.image_field_selection = None
        self._stash()
        self.tree.setCurrentItem(self.tree.topLevelItem(self.tree.topLevelItemCount() - 1))
        self.open_target.clear()
        self.open_target.addItem("All datasets in this file", None)
        for key, entry in dataset_items(self.parsed):
            self.open_target.addItem(entry_title(self.parsed, key, entry), key)
        self._fill_export_tree()
        if self._focus_key:
            for item_id, info in self.datasetnode_info.items():
                if info.get("key") == self._focus_key:
                    iterator = self.tree.invisibleRootItem()
                    pending = [iterator]
                    while pending:
                        node = pending.pop()
                        if self._item_id(node) == item_id:
                            self.tree.setCurrentItem(node)
                            self.tree.scrollToItem(node)
                            break
                        pending.extend(node.child(i) for i in range(node.childCount()))
            self._focus_key = None

    def _on_parse_failed(self, error):
        if self._reload_path is not None:
            self._reload_path = None
            self._worker = None
            self._parse_button.setEnabled(True)
            self.sources_tree.setEnabled(True)
            self.tasks.setEnabled(True)
            self.tree.setEnabled(True)
            self._error(f"Reload failed; previous parsed views and working choices were retained: {error}")
            QTimer.singleShot(0, self._parse_next)
            return
        super()._on_parse_failed(error)
        self._store_parse_result({})
        self.open_target.clear()
        self.sources_tree.setEnabled(True)
        self.tasks.setEnabled(True)
        self.tree.setEnabled(True)
        self._status.setText(f"Parse failed: {error}")
        QTimer.singleShot(0, self._parse_next)

    def _fill_export_tree(self, paths=None):
        from .export_contents import ExportContents
        paths = paths or ([self._current_path] if self._current_path and self.parsed else [])
        states = copy.deepcopy(self._source_state)
        if self._current_path:
            states.setdefault(self._current_path, {}).update(
                fields=copy.deepcopy(self.field_selection),
                images=None if self.image_field_selection is None else sorted(self.image_field_selection),
                sequences=copy.deepcopy(self.sequence_selection))
        old = getattr(self, "_export_contents", None)
        if old is not None:
            self._export_fields_dialog.layout().removeWidget(old)
            old.deleteLater()
        else:
            self._export_fields_dialog.layout().removeWidget(self.export_tree)
            self.export_tree.deleteLater()
        self._export_contents = ExportContents(
            {path: self._parsed_sources[path] for path in paths if path in self._parsed_sources}, states,
            {name: check.isChecked() for name, check in self.component_checks.items()}, self._capture_fields,
            self._export_fields_dialog)
        self._export_fields_dialog.layout().insertWidget(0, self._export_contents, 1)
        trees = [tree for trees in self._export_contents.trees.values() for tree in trees]
        # The first column also provides the familiar single-file tree handle.
        self.export_tree = trees[0] if trees else QTreeWidget(self._export_contents)
        if not trees:
            self.export_tree.hide()

    def _capture_fields(self, *_args):
        if self._export_syncing or not hasattr(self, "_export_contents"):
            return
        for path, choices in self._export_contents.payload().items():
            self._source_state.setdefault(path, {}).update(copy.deepcopy(choices))
            if path == self._current_path:
                self.field_selection = copy.deepcopy(choices["fields"])
                self.image_field_selection = None if choices["images"] is None else set(choices["images"])
                self.sequence_selection = copy.deepcopy(choices["sequences"])
        self._start_export_estimate()

    def _selected_folder_roots(self):
        roots = set()
        for item in self.sources_tree.selectedItems():
            node = item
            while node is not None:
                data = node.data(0, ROLE) or {}
                root = data.get("folder") or data.get("folder_root")
                if root:
                    roots.add(root)
                    break
                node = node.parent()
        return roots

    def _sync_recursion(self):
        roots = self._selected_folder_roots()
        self.recursive_check.blockSignals(True)
        self.recursive_check.setEnabled(bool(roots))
        self.recursive_check.setChecked(bool(roots) and all(self._folder_recursive.get(root, False) for root in roots))
        self.recursive_check.blockSignals(False)

    def _recursion_changed(self, enabled):
        for root in self._selected_folder_roots():
            self._folder_recursive[root] = bool(enabled)

    def _all_fields(self):
        for check in self.component_checks.values():
            check.setChecked(True)
        self._reset_export_contents()

    def _reset_export_contents(self):
        paths = list(self._export_contents.trees) if self._export_fields_dialog.isVisible() else [self._current_path]
        for path in paths:
            self._source_state.setdefault(path, {}).update(fields={}, images=None, sequences={})
        self.field_selection = {}
        self.image_field_selection = None
        self.sequence_selection = {}
        self._fill_export_tree(paths)
        self._start_export_estimate()

    @gui_action("Choose export contents")
    def _edit_export_contents(self):
        self._stash()
        saved = copy.deepcopy((self._source_state, self.field_selection,
                               self.image_field_selection, self.sequence_selection))
        paths = self._selected_file_paths()
        self._fill_export_tree(paths)
        self._export_fields_dialog.setWindowTitle("Datasets / Fields included - selected MSR files")
        if self._export_fields_dialog.exec() == QDialog.DialogCode.Accepted:
            self._capture_fields()
        else:
            (self._source_state, self.field_selection,
             self.image_field_selection, self.sequence_selection) = saved
            self._fill_export_tree()
            self._start_export_estimate()

    def _selected_export_components(self):
        components = super()._selected_export_components()
        checks = getattr(self, "component_checks", {})
        return [(kind, array) for kind, array in components if kind not in checks or checks[kind].isChecked()]

    def _selected_image_uncompressed_bytes(self):
        checks = getattr(self, "component_checks", {})
        if "images" in checks and not checks["images"].isChecked():
            return 0, 0
        return super()._selected_image_uncompressed_bytes()

    def _update_export_estimate_label(self, _checked=False, *, calculating=False):
        super()._update_export_estimate_label(_checked, calculating=calculating)
        if self.parsed and hasattr(self, "component_checks"):
            if not self._selected_export_components():
                count, _size = self._selected_image_uncompressed_bytes()
                self._export_size_label.setText(f"Current file: no numeric datasets selected; {count} image series. "
                                                "Sequence / metadata / search outputs are additional.")
            else:
                self._export_size_label.setText(self._export_size_label.text()
                                                + " Current file only; standalone JSON/search metadata is additional.")

    @gui_action("Apply export choices")
    def _apply_to_checked(self):
        self._capture_fields()
        entries = dataset_items(self.parsed)
        names = [entry_label(entry) for _key, entry in entries]
        if len(set(names)) != len(names):
            raise ValueError("This file has repeated dataset labels; choose fields per file instead.")
        rules = {entry_label(entry): copy.deepcopy(self.field_selection.get(key, {}))
                 for key, entry in entries}
        image_names = None
        if self.image_field_selection is not None:
            image_names = [series["name"] for series in self._gather_image_series_for_dialog()
                           if int(series["raw_index"]) in self.image_field_selection]
        if QMessageBox.question(
                self, "Apply export choices", "Apply these dataset/field choices by dataset name to the current Export scope?\n"
                "Images match by series name. Unmatched datasets keep all fields. Ambiguous names fail explicitly.",
                QMessageBox.StandardButton.Apply | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel) != QMessageBox.StandardButton.Apply:
            return
        for path in self._export_paths():
            if path != self._current_path:
                state = self._source_state.setdefault(path, {})
                state.update(fields=copy.deepcopy(rules), image_names=image_names, images=None)
        self._status.setText("Export choices applied by name to the Export scope; previews and Open are unaffected.")

    def _context_entry(self, component=None):
        selected = self._selected_source_entries()
        if component is not None and len(selected) != 1:
            selected = [(path, key, entry) for path, key, entry in selected
                        if entry.get(component) is not None and getattr(entry[component], "size", 0)]
        if not selected:
            return None
        number = 0
        if len(selected) > 1:
            titles = [f"{Path(path).name} | {entry_title(self._parsed_sources[path], key, entry)}"
                      for path, key, entry in selected]
            if len(set(titles)) != len(titles):
                titles = [f"{entry_title(self._parsed_sources[path], key, entry)} | {path}"
                          for path, key, entry in selected]
            title, ok = QInputDialog.getItem(self, "Preview dataset", "Dataset:", titles, 0, False)
            if not ok:
                return None
            number = titles.index(title)
        path, key, entry = selected[number]
        if path != self._current_path:
            self._activate_parsed_source(path)
        return key, entry

    @gui_action("Preview MSR data")
    def _preview(self):
        self._ctx_preview()

    @gui_action("Preview localization scatter")
    def _preview_localizations(self):
        from .preview_data import MAX_PLOT_ROWS, MAX_SELECTIONS
        selected = self._selected_source_entries()
        if len(selected) > MAX_SELECTIONS:
            self._inspection_note(f"Select at most {MAX_SELECTIONS} datasets for localization QC at once.")
            return
        for path, key, entry in selected:
            values = entry.get("_mfx")
            if values is None:
                continue
            if "itr" in (values.dtype.names or ()) and values["itr"].dtype.names:
                loc = np.asarray(values["itr"]["loc"][:, -1])
            else:
                loc = np.asarray(values["loc"])
                if loc.ndim == 3:
                    loc = loc[:, -1]
            stride = max(1, int(np.ceil(len(loc) / MAX_PLOT_ROWS)))
            parsed = self._parsed_sources.get(path, self.parsed)
            self._plot_data(loc[::stride] * 1e9, f"Preview — {Path(path).name} | {entry_title(parsed, key, entry)}",
                            "Localizations (nm; QC sample, at most 20,000 rows)", "scatter")

    @gui_action("View acquisition sequence")
    def _view_sequence(self):
        from dataclasses import replace

        from minflux_viewer.core.acquisition_sequence import sequences_from_mfx_attrs
        from minflux_viewer.ui.tools.sequence_viewer import open_sequence_window
        selected = self._selected_source_entries()
        sources, available, missing = [], [], []
        for path, key, entry in selected:
            parsed = self._parsed_sources.get(path, self.parsed)
            name = entry_title(parsed, key, entry)
            sequences = sequences_from_mfx_attrs(native_metadata(entry).get("mfx", {}), origin=path)
            label = f"{Path(path).name} | {name}"
            (available if sequences else missing).append(label)
            for source in sequences:
                sources.append(replace(source, label=f"{Path(path).name} | {name} | {source.label}"))
        if sources:
            open_sequence_window(self, sources, title="Selected acquisition sequences",
                                 source_key=repr([(p, k) for p, k, _e in selected]), prefs=getattr(self._state, "prefs", None))
            self._view_notice("acquisition sequence", available, available=True)
        if missing or not selected:
            self._view_notice("acquisition sequence", missing)

    def _view_notice(self, kind, names, *, available=False, error=None, operation=None):
        target = "; ".join(names) or "no file/dataset selected"
        if error is not None:
            label = f"{operation}..." if operation else f"View {kind}..."
            level, body = "ERROR", f"{label}: {target}: {error}"
        elif available:
            level, body = "INFO", f"View {kind}...: {target}"
        else:
            level, body = "INFO", f"No {kind} available: {target}"
        message = f"[{level}] {body}"
        if self._state is not None:
            self._state.log(body, level)
        else:
            self.log(message)
        self._status.setText(message)
        if error is not None or not available:
            QApplication.beep()
            QMessageBox.warning(self, "MSR Reader", message)

    @gui_action("View MBM / Drift / Alignment")
    def _view_mbm(self):
        from minflux_viewer.ui.common.modeless import show_modeless

        from .mbm_workspace import MbmWorkspace
        if self._preview_task is not None or self._viewer_open_task is not None or self._conversion_task is not None:
            return
        selected = self._selected_source_entries()
        if not selected:
            self._view_notice("mbm info", [])
            return
        path = self._current_path if any(value[0] == self._current_path for value in selected) else selected[0][0]
        existing = getattr(self, "_mbm_workspace", None)
        keys = [key for source, key, _entry in selected if source == path]
        if qobject_alive(existing):
            if existing.path == path:
                if set(existing._keys()) != set(keys):
                    existing._populate(keys)
                    existing._choices_changed()
                    existing.refresh()
                existing.show()
                existing.raise_()
                existing.selection_scope.setVisible(len({source for source, _key, _entry in selected}) > 1)
                existing.selection_scope.setText("Multiple files selected. This tool operates on one file at a time; choose a source above.")
                return existing
            if not existing.confirm_discard_undo():
                existing.show()
                existing.raise_()
                return existing
            existing.close()
        window = self._mbm_workspace = MbmWorkspace(self, path, keys)
        window.selection_scope.setText("Multiple files selected. This tool operates on one file at a time; choose a source above.")
        window.selection_scope.setVisible(len({source for source, _key, _entry in selected}) > 1)
        self._show_child_dialog(window)
        show_modeless(window, self)
        window.refresh()
        return window

    def _on_show_beads_drift(self):
        return self._view_mbm()

    @gui_action("Preview confocal signal mapping")
    def _map_confocal_preview(self):
        from .mapping_preview import start_mapping_preview
        selected = self._context_entry()
        if selected is not None:
            start_mapping_preview(self, *selected)

    def _preview_finished(self):
        self._preview_task = None
        if self._conversion_task is None and self._viewer_open_task is None:
            self.sources_tree.setEnabled(True)
            self._beads_drift_btn.setEnabled(True)
            for dialog in self._child_dialogs:
                dialog.setEnabled(True)

    @gui_action("View image series")
    def _view_images(self):
        paths = self._selected_file_paths()
        missing = []
        for path in paths:
            try:
                if path == self._current_path:
                    opened = self._view_current_images()
                else:
                    parsed = self._parsed_sources[path]
                    series = self._gather_image_series_for_dialog(parsed=parsed, raise_errors=True)
                    opened = self._open_obf_series_group([int(item["raw_index"]) for item in series],
                                                         parsed=parsed, raise_errors=True)
            except (OSError, ValueError, RuntimeError) as error:
                self._view_notice("image series", [Path(path).name], error=error)
                continue
            if opened:
                self._view_notice("image series", [Path(path).name], available=True)
            else:
                missing.append(Path(path).name)
        if missing or not paths:
            self._view_notice("image series", missing)

    def _view_current_images(self):
        series = self._gather_image_series_for_dialog(raise_errors=True)
        current = self.tree.currentItem()
        info = self.nodeinfo.get(self._item_id(current), {}) if current is not None else {}
        raw = info.get("index") if info.get("type") in {"image_series", "legacy_series"} else None
        if raw is None and current is not None:
            dataset = self._dataset_item_of(current)
            if dataset is not None:
                key = self.datasetnode_info.get(self._item_id(dataset), {}).get("key")
                entry = dict(dataset_items(self.parsed)).get(key, {})
                did = entry.get("did")
                raw = next((s["raw_index"] for s in series if did and s.get("source_did") == did), None)
        indices = [int(s["raw_index"]) for s in series]
        if raw is not None and int(raw) in indices:
            indices.remove(int(raw))
            indices.insert(0, int(raw))
        return self._open_obf_series_group(indices, parsed=self.parsed, raise_errors=True)

    def _open_obf_series_group(self, raw_indices, *, parsed=None, raise_errors=False):
        if parsed is not None:
            return super()._open_obf_series_group(raw_indices, parsed=parsed, raise_errors=raise_errors)
        selected = {}
        for item in self.tree.selectedItems():
            info = self.nodeinfo.get(self._item_id(item), {})
            path = self._root_path(item)
            if path and info.get("type") in {"image_series", "legacy_series"}:
                selected.setdefault(path, []).append(int(info["index"]))
        if len(selected) > 1:
            opened = [super(MsrWorkspaceDialog, self)._open_obf_series_group(indices, parsed=self._parsed_sources[path], raise_errors=raise_errors)
                      for path, indices in selected.items()]
            return any(opened)
        return super()._open_obf_series_group(raw_indices, raise_errors=raise_errors)

    def _context_view_actions(self, menu, item):
        actions = {}
        for title, callback in (("Localization scatter…", self._preview_localizations),
                                ("View acquisition sequence…", self._view_sequence),
                                ("View mbm info…", self._view_mbm),
                                ("View image series…", self._view_images)):
            actions[menu.addAction(title)] = callback
        menu.addSeparator()
        return actions

    def _load_array_for_path(self, zroot, path):
        if path == "mfx" or path.startswith("mfx/"):
            for _key, entry in self._inspection_entries():
                if entry.get("zroot") is zroot and entry.get("_mfx") is not None:
                    array = entry["_mfx"]
                    for part in path.split("/")[1:]:
                        array = array[part]
                    return np.asarray(array)
        return super()._load_array_for_path(zroot, path)

    def _inspection_entries(self):
        return [entry for parsed in self._parsed_sources.values() for entry in dataset_items(parsed)]

    def _viewer_import_plan(self):
        key = self.open_target.currentData()
        return {k: None for k, _entry in dataset_items(self.parsed) if key is None or key == k}

    def _alignment_datasets(self):
        selected = self._selected_source_entries()
        if len({path for path, _key, _entry in selected}) > 1:
            raise ValueError("Select datasets within one MSR file for Reader channel alignment. "
                             "Bead IDs are scoped to their source file.")
        return [entry for _path, _key, entry in selected]

    @gui_action("Align selected channels")
    def on_align_channel(self):
        window = self._view_mbm()
        if window is not None:
            window.tabs.setCurrentIndex(3)
        return window

    @gui_action("Open in MINFLUX viewer")
    def _on_open_in_viewer(self):
        if self._state is None or self._viewer_open_task is not None or self._preview_task is not None:
            return
        parsed, path = self.parsed, self._current_path
        keys = list(self._viewer_import_plan())
        prefs = copy.deepcopy(self._state.prefs)
        def work(report):
            logs = []
            datasets = build_datasets(parsed, path, prefs=prefs, keys=keys, log=logs.append,
                                      progress=lambda value: report(f"Opening {Path(path).name}: {value:.0%}"))
            return datasets, logs
        task = BackgroundTask(work, description=f"Open {Path(path).name}", category="load")
        def done(result):
            self._deliver_plain_open(result, parsed, path)
        task.signals.done.connect(done)
        task.signals.stage.connect(self._status.setText)
        task.signals.stage.connect(self._state.status_progress)
        task.signals.failed.connect(self._error)
        task.signals.finished.connect(self._open_finished)
        self._viewer_open_task = task
        self._set_viewer_open_running(True)
        self.sources_tree.setEnabled(False)
        self.tasks.setEnabled(False)
        for dialog in self._child_dialogs:
            dialog.setEnabled(False)
        shared_thread_pool("msr-open").start(task)

    @gui_action("Install MSR datasets")
    def _deliver_plain_open(self, result, parsed, path):
        from minflux_viewer.msr.quick_open import parsed_has_viewer_state
        from minflux_viewer.ui.common.msr_reopen import resolve_reader_reopens
        datasets, logs = result
        for line in logs:
            self.log(line)
        if not datasets:
            self._view_images()
            return
        if not resolve_reader_reopens(self._state, self._owner, self, datasets):
            self._status.setText("Open cancelled; loaded datasets are unchanged.")
            self._on_viewer_open_cancelled()
            return
        indices, existing = install_datasets(self._state, self._owner, datasets, path,
                                            restore=parsed_has_viewer_state(parsed))
        self._status.setText(f"Opened {len(indices)} dataset(s); {len(existing)} already open.")

    def _open_finished(self):
        self._viewer_open_task = None
        self._set_viewer_open_running(False)
        self.sources_tree.setEnabled(True)
        self.tasks.setEnabled(True)
        for dialog in self._child_dialogs:
            dialog.setEnabled(True)

    def _open_with_alignment(self):
        if self._viewer_open_task is not None or self._preview_task is not None:
            return
        selection = self.image_field_selection
        self.image_field_selection = set()
        try:
            super()._on_open_in_viewer()
        finally:
            self.image_field_selection = selection
        if self._viewer_open_task is not None:
            self.sources_tree.setEnabled(False)

    def _on_viewer_open_finished(self):
        super()._on_viewer_open_finished()
        self.sources_tree.setEnabled(True)

    def _export_paths(self):
        scope = self.export_scope.currentIndex()
        if scope == 0:
            return [self._current_path] if self._current_path in self._sources else []
        selected = self.sources_tree.selectedItems()
        result = []
        for path, item in self._sources.items():
            data = item.data(0, ROLE) or {}
            origin = data.get("folder_root")
            recursive = self._folder_recursive.get(origin, False)
            if scope == 2:
                include = (not origin or data.get("explicit") or recursive or Path(path).parent == Path(origin))
            else:
                include = False
                for node in selected:
                    target = node.data(0, ROLE) or {}
                    folder = target.get("folder") or target.get("directory")
                    if target.get("path") == path:
                        include = True
                    elif folder and Path(path).is_relative_to(Path(folder)):
                        root = target.get("folder") or target.get("folder_root")
                        include |= self._folder_recursive.get(root, False) or Path(path).parent == Path(folder)
            if include:
                result.append(path)
        return result

    def _job(self):
        self._stash()
        job = ConversionJob()
        for path in self._export_paths():
            item = self._sources[path]
            job.add_file(path)
            origin = (item.data(0, ROLE) or {}).get("folder_root")
            if origin:
                job._config["inputs"][-1]["relative_parent"] = str(Path(path).relative_to(origin).parent)
                job._config["inputs"][-1]["input_root"] = origin
        job.include(*(name for name, check in self.component_checks.items() if check.isChecked()))
        formats = [name for name in ("zarr", "mat", "npy", "json", "csv")
                   if getattr(self, "fmt_" + name).isChecked()]
        job.output(data_format=formats, directory=self.out_dir_edit.text().strip(),
                   conflict=self.conflict_combo.currentData(),
                   continue_on_error=self.continue_errors.isChecked(),
                   layout="mirror" if self.reproduce_tree_check.isChecked() else "per_file")
        job._config["overrides"] = copy.deepcopy(self._source_state)
        if self._current_path and self.parsed:
            job._parsed[self._current_path] = self.parsed
        return job

    @gui_action("Preview output paths")
    def _preview_paths(self):
        self._show_child_dialog(JsonViewDialog("Planned conversion paths", self._job().plan(), self))

    @gui_action("Copy conversion Python")
    def _copy_python(self):
        config = json.dumps(self._job().to_config(), indent=2)
        QApplication.clipboard().setText("from minflux_viewer.api.io import msr\nimport json\n\n"
                                        + "job = msr.from_config(json.loads(" + repr(config) + "))\nreport = job.convert()\n")
        self._status.setText("Conversion configuration copied as Python.")

    @gui_action("Convert MSR files")
    def _convert(self):
        if self._conversion_task is not None:
            return
        job = self._job()
        plan = job.plan()
        if not plan["files"]:
            self._status.setText("No MSR files are selected for conversion.")
            return
        from minflux_viewer.ui.common.modeless import show_modeless

        from .conversion_status import ConversionStatusDialog

        def work(report):
            def checkpoint():
                if task.is_cancelled:
                    raise BackgroundTaskCancelled
            def progress(done, total, label):
                checkpoint()
                report(f"{done / max(total, 1e-9):.1%} {label}")
                task.signals.progress.emit(done, total, str(label))
            return job.convert(progress=progress, check_cancelled=checkpoint)

        task = BackgroundTask(
            work,
            description=f"Convert {len(plan['files'])} MSR file(s)", category="msr-export", commits_output=True)
        task.signals.progress.connect(self._conversion_progress)
        task.signals.failed.connect(self._conversion_failed)
        task.signals.done.connect(self._conversion_done)
        task.signals.cancelled.connect(lambda: self._conversion_stopped(job, plan))
        task.signals.delivery_discarded.connect(lambda: self._conversion_stopped(job, plan))
        task.signals.finished.connect(self._conversion_finished)
        self._conversion_task = task
        self._conversion_job, self._conversion_plan = job, plan
        self._conversion_status = ConversionStatusDialog(job.to_config()["directory"], len(plan["files"]))
        self._conversion_status.stop_requested.connect(self._stop_conversion)
        show_modeless(self._conversion_status, self)
        self.sources_tree.setEnabled(False)
        self.tasks.setEnabled(False)
        self.tree.setEnabled(False)
        self._beads_drift_btn.setEnabled(False)
        for dialog in self._child_dialogs:
            dialog.setEnabled(False)
        self._progress_row.show()
        self._progress_bar.setRange(0, 1000)
        self._progress_bar.setValue(0)
        self._progress_bar.setFormat("%p%")
        shared_thread_pool("msr-work").start(task)

    def _live_conversion_status(self):
        if not qobject_alive(self._conversion_status):
            self._conversion_status = None
        return self._conversion_status

    def _conversion_stage(self, message):
        if self._parse_closed:
            return
        self._status.setText(str(message))
        owner = self._owner
        if owner is not None and not getattr(owner, "_is_shutting_down", False):
            status_bar = getattr(owner, "statusBar", None)
            if callable(status_bar):
                status_bar().showMessage("MSR export: " + str(message)[:240])

    def _conversion_progress(self, done, total, label):
        if self._parse_closed or self._conversion_task is None or self._conversion_task.is_cancelled:
            return
        self._conversion_stage(f"{done / max(total, 1e-9):.1%} {label}")
        self._progress_bar.setValue(max(0, min(999, round(1000 * done / max(total, 1e-9)))))
        status = self._live_conversion_status()
        if status is not None:
            status.update_progress(done, total, label)

    def _conversion_done(self, result):
        if self._parse_closed:
            return
        self._conversion_stage(f"Conversion: {result['completed']} completed, {result['failed']} failed, "
                               f"{result.get('stopped', 0)} stopped, {result.get('pending', 0)} pending.")
        status = self._live_conversion_status()
        if status is not None:
            status.finish(result)

    def _conversion_failed(self, error):
        if self._parse_closed:
            return
        result = self._conversion_job.report or dict(completed=0, failed=0, stopped=0,
                                                     pending=len(self._conversion_plan["files"]), files=[])
        self._conversion_stage(f"Conversion failed: {error}")
        status = self._live_conversion_status()
        if status is not None:
            status.finish(result, error=error)

    def _conversion_stopped(self, job, plan):
        if self._parse_closed:
            return
        result = job.report
        if result is None:
            files = [{**item, "status": "pending", "outputs": []} for item in plan["files"]]
            result = dict(files=files, skipped=[], completed=0, failed=0, stopped=0, pending=len(files))
        self._conversion_done(result)

    def _conversion_finished(self):
        if self._parse_closed:
            return
        self._conversion_task = None
        self._conversion_job = self._conversion_plan = None
        self.sources_tree.setEnabled(True)
        self.tasks.setEnabled(True)
        self.tree.setEnabled(True)
        self._beads_drift_btn.setEnabled(True)
        for dialog in self._child_dialogs:
            dialog.setEnabled(True)
        self._progress_row.hide()

    def _stop_conversion(self):
        if self._preview_task is not None:
            self._preview_task.cancel()
            self._status.setText("Stopping QC preview at the next safe checkpoint.")
            return
        if self._conversion_task is not None:
            self._conversion_task.cancel()
            status = self._live_conversion_status()
            if status is not None:
                status.stopping()
            self._conversion_stage("Stopping at the next safe checkpoint; completed outputs are retained.")

    def _source_menu(self, position):
        item = self.sources_tree.itemAt(position)
        if item is None:
            return
        if not item.isSelected():
            self.sources_tree.clearSelection()
            item.setSelected(True)
        menu = QMenu(self)
        parse = menu.addAction("Parse MSR file")
        location = menu.addAction("Open file location")
        remove = menu.addAction("Remove")
        action = menu.exec(self.sources_tree.viewport().mapToGlobal(position))
        if action is parse:
            self._parse_inputs()
        elif action is location:
            self._open_source_locations()
        elif action is remove:
            self._remove_sources()

    def _open_source_locations(self):
        for item in self.sources_tree.selectedItems():
            self._open_source_location(item)

    @gui_action("Open file location")
    def _open_source_location(self, item):
        data = item.data(0, ROLE) or {}
        value = data.get("path") or data.get("folder") or data.get("directory")
        if not value:
            raise ValueError("The selected input has no file location")
        self._reveal_source_path(value)

    @gui_action("Open file location")
    def _reveal_source_path(self, value):
        path = Path(value)
        if not path.exists():
            raise FileNotFoundError(f"This input is no longer available: {path}")
        if path.is_dir():
            if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
                raise OSError(f"Could not open folder: {path}")
        else:
            from minflux_viewer.ui.common.file_manager import reveal_in_file_manager
            reveal_in_file_manager(path)

    @gui_action("Remove MSR inputs")
    def _remove_sources(self):
        self._stash()
        selected = self.sources_tree.selectedItems()
        pending = list(selected)
        paths = set()
        folders = set()
        while pending:
            item = pending.pop()
            data = item.data(0, ROLE) or {}
            if data.get("path"):
                paths.add(data["path"])
            if data.get("folder"):
                folders.add(data["folder"])
            pending.extend(item.child(i) for i in range(item.childCount()))
        if any(self._source_state.get(path, {}).get("corrections") for path in paths):
            if QMessageBox.question(self, "Remove inputs", "Discard the working correction recipes for these inputs?",
                                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                                    QMessageBox.StandardButton.Cancel) != QMessageBox.StandardButton.Yes:
                return
        for path in paths:
            self._sources.pop(path, None)
            self._source_state.pop(path, None)
            self._parsed_sources.pop(path, None)
        self._building_roots = True
        try:
            for root in [self.tree.topLevelItem(i) for i in range(self.tree.topLevelItemCount())]:
                if self._root_path(root) in paths:
                    self._forget_root(root)
        finally:
            self._building_roots = False
        for folder in folders:
            self._folders.pop(folder, None)
            self._folder_recursive.pop(folder, None)
            self._pending_parse_folders.discard(folder)
        self._parse_queue = [path for path in self._parse_queue if path not in paths]
        self.sources_tree.blockSignals(True)
        try:
            for item in selected:
                if item.parent() not in selected:
                    if item.parent() is None:
                        self.sources_tree.takeTopLevelItem(self.sources_tree.indexOfTopLevelItem(item))
                    else:
                        item.parent().removeChild(item)
        finally:
            self.sources_tree.blockSignals(False)
        if self._current_path in paths:
            for dialog in list(self._child_dialogs):
                dialog.close()
            self._child_dialogs.clear()
            self._current_path = ""
            self._store_parse_result({})
            self.open_target.clear()
            self.export_tree.clear()
            self.viewing.setText("Viewing: no file selected")
            if self.tree.topLevelItemCount():
                self.tree.setCurrentItem(self.tree.topLevelItem(0))
                self._parsed_current_changed(self.tree.topLevelItem(0))
        self._sync_recursion()
        self._refresh_source_indices()
        self._refresh_parsed_indices()

    @gui_action("Reload active parsed file")
    def _reload(self):
        if not self._current_path or self._worker is not None or self._conversion_task is not None or self._viewer_open_task is not None or self._preview_task is not None:
            return
        try:
            path = Path(self._current_path)
            with path.open("rb") as handle:
                handle.read(1)
            stat = path.stat()
        except OSError as error:
            self._error(f"Could not reload; previous parsed views were retained: {error}")
            return
        self._stash()
        if self._source_state.get(self._current_path, {}).get("corrections"):
            if QMessageBox.question(self, "Reload MSR", "Discard working corrections and reload the source?",
                                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                                    QMessageBox.StandardButton.Cancel) != QMessageBox.StandardButton.Yes:
                return
        temporary = self._temp_dir()
        self._reload_path = self._current_path
        self._loading_revision = [stat.st_size, stat.st_mtime_ns]
        self.sources_tree.setEnabled(False)
        self.tasks.setEnabled(False)
        self.tree.setEnabled(False)
        try:
            self._start_parse_worker(self._current_path, temporary)
        except (OSError, RuntimeError) as error:
            self._on_parse_failed(str(error))

    def _error(self, message):
        self.log(f"[error] {message}")
        self._status.setText(str(message))
        QMessageBox.warning(self, "MSR Reader", str(message))

    def confirm_close(self):
        """Resolve unsaved recipes before application teardown begins."""
        self._stash()
        recipes = {path: state["corrections"] for path, state in self._source_state.items()
                   if state.get("corrections")}
        signature = json.dumps(recipes, sort_keys=True)
        if recipes and signature != self._confirmed_discard:
            choice = QMessageBox.question(
                self, "Close MSR Reader", "Working corrections are not saved to the source files.\n"
                "Export the data or copy the conversion script to retain them.\n\nClose and discard these working recipes?",
                QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel)
            if choice != QMessageBox.StandardButton.Discard:
                return False
        self._confirmed_discard = signature
        return True

    def closeEvent(self, event):
        if not self.confirm_close():
            event.ignore()
            return
        if self._conversion_task is not None:
            self._conversion_stage("Reader closed; stop requested. A native write may still be finishing.")
        self._parse_closed = True
        self._parse_queue.clear()
        self._pending_parse_folders.clear()
        retire_background_tasks(self._scans, signal_names=("done", "failed"))
        if self._preview_task is not None:
            retire_background_tasks([self._preview_task], signal_names=("done", "failed", "stage", "cancelled", "finished"))
            self._preview_task = None
        if self._conversion_task is not None:
            retire_background_tasks([self._conversion_task], signal_names=("done", "failed", "stage", "progress", "finished",
                                                                           "cancelled", "delivery_discarded"))
            result = self._conversion_job.report or dict(completed=0, failed=0, stopped=0,
                                                        pending=len(self._conversion_plan["files"]), files=[])
            status = self._live_conversion_status()
            if status is not None:
                status.finish(result, error="Reader closed; stop requested. A native write may still be finishing.")
            self._conversion_task = None
        from minflux_viewer.ui.common.modeless import close_modeless
        close_modeless(self)
        super().closeEvent(event)
