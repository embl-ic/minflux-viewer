"""One source-scoped home for native bead information, drift and registration."""
from __future__ import annotations

import copy
import json
from functools import wraps
from pathlib import Path

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from minflux_viewer.msr.entry_identity import dataset_items, entry_title
from minflux_viewer.ui.common.qt_lifecycle import gui_action, qobject_alive
from minflux_viewer.ui.tools.mbm_info_window import MbmInfoWindow

from .alignment_plot_window import AlignmentPlotWindow
from .beads_drift_dialog import BeadsDriftDialog
from .drift_correction_dialog import DriftCorrectionDialog
from .mbm_work import entries_for, prepare_alignment, prepare_drift, prepare_mbm


def mbm_action(title):
    def decorate(callback):
        @gui_action(title)
        @wraps(callback)
        def action(self, *args, **kwargs):
            try:
                return callback(self, *args, **kwargs)
            except (OSError, ValueError, TypeError) as error:
                self._notice(error=str(error), operation=title)
        return action
    return decorate


def as_page(widget):
    widget.setWindowFlags(Qt.WindowType.Widget)
    widget.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
    return widget


class MbmWorkspace(QDialog):
    def __init__(self, reader, path, selected_keys=()):
        super().__init__(None)
        self._reader = reader
        self._closed = False
        self._generation = 0
        self._task = None
        self._embedded = []
        self._data = []
        self._undo = None
        self._preview = None
        self._alignment = None
        self._beads = None
        self.setWindowTitle("MBM / Drift / Alignment")
        self.resize(1200, 900)
        root = QVBoxLayout(self)
        source_row = QHBoxLayout()
        source_row.addWidget(QLabel("Source file:"))
        self.sources = QComboBox()
        for source in reader._parsed_sources:
            self.sources.addItem(source, source)
        self.sources.setCurrentIndex(self.sources.findData(path))
        source_row.addWidget(self.sources, 1)
        root.addLayout(source_row)
        self.selection_scope = QLabel()
        self.selection_scope.setWordWrap(True)
        self.selection_scope.hide()
        root.addWidget(self.selection_scope)
        self.datasets = QListWidget()
        self.datasets.setMaximumHeight(110)
        root.addWidget(self.datasets)
        actions = QHBoxLayout()
        self.refresh_button = QPushButton("Refresh selected datasets")
        self.refresh_button.clicked.connect(self.refresh)
        actions.addWidget(self.refresh_button)
        actions.addWidget(QLabel("Alignment reference:"))
        self.reference = QComboBox()
        actions.addWidget(self.reference, 1)
        root.addLayout(actions)
        self.summary = QLabel("Choose datasets within one source file. Native bead IDs are scoped to that file.")
        self.summary.setWordWrap(True)
        root.addWidget(self.summary)
        self.tabs = QTabWidget()
        self.pages = []
        for label in ("Overview", "Beads / drift selection", "Drift correction", "Channel alignment"):
            page = QWidget()
            QVBoxLayout(page)
            self.pages.append(page)
            self.tabs.addTab(page, label)
        root.addWidget(self.tabs, 1)
        footer = QHBoxLayout()
        for text, callback in (("Preview drift correction", self.preview_drift),
                               ("Undo last correction", self.undo), ("Fit channel alignment", self.align),
                               ("Save bead summary CSV…", self.save_beads), ("Close", self.close)):
            button = QPushButton(text)
            button.clicked.connect(lambda _checked=False, action=callback: action())
            footer.addWidget(button)
        root.addLayout(footer)
        self.sources.currentIndexChanged.connect(self._source_changed)
        self.datasets.itemChanged.connect(self._choices_changed)
        self.reference.currentIndexChanged.connect(self._choices_changed)
        self._populate(selected_keys)

    @property
    def path(self):
        return self.sources.currentData()

    def _populate(self, selected=()):
        self.datasets.blockSignals(True)
        self.reference.blockSignals(True)
        self.datasets.clear()
        self.reference.clear()
        parsed = self._reader._parsed_sources.get(self.path, {})
        for key, entry in dataset_items(parsed):
            title = entry_title(parsed, key, entry)
            item = QListWidgetItem(title, self.datasets)
            item.setData(Qt.ItemDataRole.UserRole, key)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if not selected or key in selected else Qt.CheckState.Unchecked)
            self.reference.addItem(title, key)
        self.datasets.blockSignals(False)
        self.reference.blockSignals(False)

    def _source_changed(self):
        if self._undo is not None and not self.confirm_discard_undo():
            self.sources.blockSignals(True)
            self.sources.setCurrentIndex(self.sources.findData(self._undo[0][0]))
            self.sources.blockSignals(False)
            return
        self._undo = None
        self._populate()
        self._choices_changed()
        self.refresh()

    def confirm_discard_undo(self):
        if self._undo is None:
            return True
        return QMessageBox.question(
            self, "Switch bead-tool source",
            "Switch source and discard this window's Undo history?\n\n"
            "Applied corrections stay in the Reader. Only the last Undo snapshot is discarded.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel) == QMessageBox.StandardButton.Yes

    def _choices_changed(self, *_args):
        self._generation += 1
        self._preview = None
        self.summary.setText("Choices changed. Refresh the selected datasets before computing or applying results.")

    def _keys(self):
        return [self.datasets.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.datasets.count())
                if self.datasets.item(i).checkState() == Qt.CheckState.Checked]

    def _capture(self):
        parsed = self._reader._parsed_sources.get(self.path)
        if parsed is None:
            raise ValueError("The parsed source was removed. Open the bead tool again.")
        stat = Path(self.path).stat()
        revision = [stat.st_size, stat.st_mtime_ns]
        if list(parsed.get("source_revision") or revision) != revision:
            raise ValueError("Source changed on disk; reload it before using the bead tools.")
        keys = self._keys()
        if not keys:
            raise ValueError("Choose at least one dataset.")
        recipes = json.dumps({key: entry.get("drift_correction") for key, entry in dataset_items(parsed)}, sort_keys=True)
        return self.path, parsed, revision, tuple(keys), recipes, self._generation

    def _matches(self, capture):
        if capture is None or self._closed or not qobject_alive(self):
            return False
        try:
            current = self._capture()
        except (OSError, ValueError):
            return False
        return current[0] == capture[0] and current[1] is capture[1] and current[2:] == capture[2:]

    def _run(self, work, done, capture, description, *, estimated_bytes=0):
        if self._reader._preview_task is not None or self._reader._viewer_open_task is not None or self._reader._conversion_task is not None:
            raise ValueError("An inspection, open or export operation is already running.")
        def deliver(result):
            if not self._closed and qobject_alive(self):
                if self._matches(capture):
                    done(result)
                else:
                    self._notice(error="Source or choices changed; result discarded.")
        def failed(message):
            if not self._closed and qobject_alive(self):
                self._notice(error=message, operation=description)
        self._reader._start_inspection_task(work, deliver, description, quiet=True, failed=failed,
                                            estimated_bytes=estimated_bytes)
        self._task = self._reader._preview_task

    def _notice(self, *, available=False, error=None, operation=None):
        if operation == "Read MBM information":
            operation = None
        self._reader._view_notice("mbm info", [Path(self.path).name], available=available, error=error,
                                  operation=operation)

    def _replace_page(self, index, widget):
        layout = self.pages[index].layout()
        while layout.count():
            old = layout.takeAt(0).widget()
            if old is not None:
                self._retire_widget(old)
                old.deleteLater()
        layout.addWidget(widget)
        self._embedded = [value for value in self._embedded if qobject_alive(value)]
        if isinstance(widget, (MbmInfoWindow, BeadsDriftDialog, DriftCorrectionDialog, AlignmentPlotWindow, QTabWidget)):
            self._embedded.append(widget)

    @staticmethod
    def _retire_widget(widget):
        for kind in (MbmInfoWindow, BeadsDriftDialog, DriftCorrectionDialog, AlignmentPlotWindow):
            for child in widget.findChildren(kind):
                if qobject_alive(child):
                    child.close()
        widget.close()

    @mbm_action("Read MBM information")
    def refresh(self):
        capture = self._capture()
        _path, parsed, _revision, keys, _recipes, _generation = capture
        entries = entries_for(parsed, keys)
        def done(data):
            self._data = data
            self._prepared_capture = capture
            self._preview = self._alignment = None
            pages = QTabWidget()
            built = set()
            shown = []
            for entry in data:
                if entry["beads"]:
                    page = QWidget()
                    QVBoxLayout(page)
                    pages.addTab(page, entry["name"])
                    shown.append(entry)
            def show_overview(index):
                if index in built or index < 0 or index >= len(shown):
                    return
                entry = shown[index]
                info = MbmInfoWindow(entry["name"], entry["beads"], data_bounds_nm=entry["bounds"],
                                     acquisition_rois=entry["rois"], prefs=self._reader._state.prefs if self._reader._state else {})
                pages.widget(index).layout().addWidget(as_page(info))
                built.add(index)
            pages.currentChanged.connect(show_overview)
            self._replace_page(0, pages)
            show_overview(0)
            available = {int(bead["gri"]) for entry in data for bead in entry["beads"]}
            recorded = set.intersection(*(entry["recorded"] for entry in data)) if data else set()
            saved = self._reader._source_state.get(self.path, {}).get("beads")
            unchecked = self._reader._bead_unchecked_gris if self.path == self._reader._current_path else saved
            if unchecked is None:
                unchecked = available - recorded
            self._beads = BeadsDriftDialog(data, unchecked_gris=unchecked, embedded=True,
                                          apply_selection=self._commit_selection, drift_correction=lambda _gris: self.preview_drift(),
                                          prefs=getattr(self._reader._state, "prefs", {}))
            self._replace_page(1, as_page(self._beads))
            for index in (2, 3):
                self._replace_page(index, QLabel("Prepare a preview using the controls below."))
            self.summary.setText("Recorded-used bead IDs: " + "; ".join(
                f"{item['name']}: {sorted(item['recorded'])}" for item in data)
                + ". Checkboxes define the working subset; Use selected beads remembers it without changing coordinates.")
            self._notice(available=bool(available))
        self._run(lambda report: prepare_mbm(parsed, entries, report), done, capture, "Read MBM information")

    def _selection(self):
        if self._beads is None or not self._matches(self._prepared_capture):
            raise ValueError("Refresh the selected source/datasets before continuing.")
        return self._beads.selected_gris()

    def _store_choices(self, unchecked):
        reader = self._reader
        parsed = reader._parsed_sources[self.path]
        state = reader._source_state.setdefault(self.path, {})
        stat = Path(self.path).stat()
        state["revision"] = list(parsed.get("source_revision") or [stat.st_size, stat.st_mtime_ns])
        state["beads"] = sorted(unchecked)
        state["corrections"] = {key: copy.deepcopy(entry["drift_correction"]) for key, entry in dataset_items(parsed)
                                if entry.get("drift_correction")}
        if self.path == reader._current_path:
            reader._bead_unchecked_gris = set(unchecked)
            reader._stash()

    @mbm_action("Remember selected beads")
    def _commit_selection(self, unchecked):
        self._selection()
        self._store_choices(unchecked)
        self._reader.log(f"[INFO] Bead selection remembered: {Path(self.path).name}; excluded {sorted(unchecked)}")

    @mbm_action("Preview bead drift correction")
    def preview_drift(self):
        selected = self._selection()
        if not selected:
            raise ValueError("Select at least one usable bead.")
        capture = self._capture()
        entries = entries_for(capture[1], capture[3])
        def done(results):
            if not any("preview" in result for result in results):
                self._notice(error="; ".join(result.get("preview_error", "No correction") for result in results))
            self._preview = (capture, set(selected), results)
            dialog = DriftCorrectionDialog(results, selected, apply_prepared=self.apply_drift)
            dialog.rejected.connect(lambda: setattr(self, "_preview", None))
            self._replace_page(2, as_page(dialog))
            self.tabs.setCurrentIndex(2)
        estimate = sum(len(entry["_mfx"]) * 192 + entry["_mbm"].nbytes * 8 for _key, entry in entries
                       if entry.get("_mfx") is not None and entry.get("_mbm") is not None)
        self._run(lambda report: prepare_drift(entries, selected, report), done, capture,
                  "Prepare selected-bead drift correction", estimated_bytes=estimate)

    @mbm_action("Apply selected-bead drift correction")
    def apply_drift(self):
        if self._preview is None:
            raise ValueError("Prepare a drift preview first.")
        capture, selected, results = self._preview
        if not self._matches(capture) or self._selection() != selected:
            raise ValueError("Source or bead selection changed; prepare a new preview.")
        applied = [result for result in results if "preview" in result]
        mapping = dict(dataset_items(capture[1]))
        for result in applied:
            target = mapping[result["key"]]["_mfx"]["loc"]
            if not target.flags.writeable or target.shape != result["preview"]["coordinates"].shape:
                raise ValueError("The target coordinates changed or are read-only.")
        for result in applied:
            entry, preview = mapping[result["key"]], result["preview"]
            entry["_mfx"]["loc"] = preview["coordinates"]
            entry["drift_correction"] = {field: copy.deepcopy(preview["stats"][field]) for field in
                                          ("gris", "smooth_samples", "reference", "reference_offset")}
        self._store_choices(self._beads.unchecked_gris())
        self._preview = None
        self._generation += 1
        self._prepared_capture = self._capture()
        self._undo = (self._prepared_capture, applied)
        self._alignment = None
        self._replace_page(3, QLabel("Correction changed coordinates; fit alignment again."))
        self._replace_page(0, QLabel("Correction changed localization bounds. Refresh to rebuild the overview."))
        self.summary.setText("Drift correction applied to Reader working coordinates. Open in MINFLUX viewer offers update/copy when needed. Source files are unchanged.")
        self._reader.log(f"[INFO] Drift correction applied: {Path(self.path).name}; {len(applied)} dataset(s); beads {sorted(selected)}")

    @mbm_action("Undo Reader drift correction")
    def undo(self):
        if self._undo is None:
            return
        capture, results = self._undo
        path, parsed = capture[:2]
        if any(task is not None for task in (self._reader._preview_task, self._reader._viewer_open_task, self._reader._conversion_task)):
            raise ValueError("Wait for the running operation before Undo.")
        if self.path != path or self._reader._parsed_sources.get(path) is not parsed:
            raise ValueError("The undo source changed.")
        stat = Path(path).stat()
        if capture[2] != [stat.st_size, stat.st_mtime_ns]:
            raise ValueError("The undo source changed on disk.")
        mapping = dict(dataset_items(parsed))
        # Undo belongs to the applied targets, independently of later inspection choices.
        # Validate every target before changing any, using bounded comparison temporaries.
        for result in results:
            entry = mapping.get(result["key"])
            preview = result["preview"]
            expected_recipe = {field: preview["stats"][field] for field in
                               ("gris", "smooth_samples", "reference", "reference_offset")}
            if entry is None or entry.get("_mfx") is not result["mfx"] or entry.get("drift_correction") != expected_recipe:
                raise ValueError("The corrected dataset or recipe changed; Undo would replace newer work.")
            target = entry["_mfx"]["loc"]
            if not target.flags.writeable or target.shape != preview["coordinates"].shape:
                raise ValueError("The corrected coordinate array changed or is read-only.")
            for start in range(0, len(target), 100_000):
                expected = preview["coordinates"][start:start + 100_000].astype(target.dtype, copy=False)
                if not np.array_equal(target[start:start + 100_000], expected, equal_nan=True):
                    raise ValueError("Corrected coordinates changed; Undo would replace newer work.")
        for result in results:
            entry, preview = mapping[result["key"]], result["preview"]
            entry["_mfx"]["loc"] = preview["previous"]
            entry.pop("drift_correction", None)
            if preview["recipe"]:
                entry["drift_correction"] = preview["recipe"]
        self._undo = self._preview = self._alignment = None
        self._store_choices(self._bead_unchecked_gris)
        self._generation += 1
        self._prepared_capture = self._capture() if self._keys() else None
        self._replace_page(2, QLabel("Previous working coordinates restored."))
        self._replace_page(3, QLabel("Coordinates restored; fit alignment again."))
        self._replace_page(0, QLabel("Coordinates restored. Refresh to rebuild the overview."))
        self._reader.log(f"[INFO] Drift correction undone: {Path(self.path).name}")

    @mbm_action("Align selected channels")
    def align(self):
        selected = self._selection()
        capture = self._capture()
        reference = self.reference.currentData()
        if reference not in capture[3] or len(capture[3]) < 2:
            raise ValueError("Select at least two datasets including the reference for alignment.")
        transform = self._reader._mbm_transform_type()
        def done(payload):
            results, data = payload
            self._commit_selection(self._beads.unchecked_gris())
            self._alignment = AlignmentPlotWindow(results, self, requested_transform_type=transform,
                                                  prefs=getattr(self._reader._state, "prefs", {}))
            bounds = [entry["bounds"] for entry in data if entry["bounds"] is not None]
            if bounds:
                self._alignment.data_bounds_nm = (np.min([b[0] for b in bounds], axis=0), np.max([b[1] for b in bounds], axis=0))
                self._alignment._draw()
            self._replace_page(3, as_page(self._alignment))
            self.tabs.setCurrentIndex(3)
            self.summary.setText("Alignment preview / CSV for the selected beads. Native coordinates are unchanged. "
                                 "Advanced Open separately chooses its reference and recomputes registration using its recorded-used bead policy and remembered exclusions.")
            self._reader.log(f"[INFO] Channel alignment displayed: {Path(self.path).name}; reference {self.reference.currentText()}")
        def work(report):
            return (prepare_alignment(capture[1], capture[3], reference, selected, transform, report),
                    prepare_mbm(capture[1], entries_for(capture[1], capture[3]), report))
        self._run(work, done, capture, "Fit selected channels")

    @property
    def _bead_unchecked_gris(self):
        return self._beads.unchecked_gris() if self._beads is not None else set()

    @_bead_unchecked_gris.setter
    def _bead_unchecked_gris(self, excluded):
        self._selection()
        for gri in self._beads._gri_checked:
            self._beads._on_toggle(gri, gri not in excluded)
        self._store_choices(excluded)
        self._preview = None

    def log(self, message):
        self._reader.log(message)

    def _channel_alignment_defaults(self):
        folder = self._reader.out_dir_edit.text().strip() or str(Path(self.path).parent)
        stem = Path(self.path).stem
        return {"beads": str(Path(folder) / f"{stem}_matched_bead_summary.csv"),
                "transform": str(Path(folder) / f"{stem}_channel_transform.csv")}

    def _write_alignment_transform_csv(self, path, results):
        self._selection()
        self._reader._write_alignment_transform_csv(path, results)

    @mbm_action("Save bead summary")
    def save_beads(self):
        self._selection()
        if self._alignment is None or not qobject_alive(self._alignment):
            raise ValueError("Fit channel alignment before saving its bead summary.")
        if any(not current["valid"] for current in self._alignment._current):
            raise ValueError("The current bead subset cannot define an alignment.")
        from minflux_viewer.core.bead_alignment import align_channels_from_bead_positions
        results = []
        for base, current in zip(self._alignment._base, self._alignment._current):
            keep = current["included"]
            results.append(align_channels_from_bead_positions(
                base["ref_name"], base["mov_name"], base["bead_ids"][keep], base["ref_xyz"][keep], base["mov_xyz"][keep],
                base["ref_counts"][keep], base["mov_counts"][keep], transform_type=self._alignment._requested_transform_type))
        path, _filter = QFileDialog.getSaveFileName(self, "Save current matched bead summary", "matched_beads.csv", "CSV (*.csv)")
        if path:
            self._reader._write_alignment_beads_csv(path, results)

    def _retire(self):
        if self._closed:
            return
        self._closed = True
        self._generation += 1
        if self._task is not None and self._reader._preview_task is self._task:
            self._task.cancel()
        for widget in self._embedded:
            if qobject_alive(widget):
                self._retire_widget(widget)
        self._preview = self._undo = None
        self._embedded.clear()
        self._data.clear()
        self._beads = self._alignment = self._task = None
        self._prepared_capture = None
        if getattr(self._reader, "_mbm_workspace", None) is self:
            self._reader._mbm_workspace = None

    def done(self, result):
        self._retire()
        super().done(result)

    def closeEvent(self, event):  # noqa: N802
        self._retire()
        super().closeEvent(event)
