"""Compact, retained progress and results for an MSR conversion job."""
from __future__ import annotations

import time

from PyQt6.QtCore import Qt, QTimer, QUrl, pyqtSignal
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from minflux_viewer.core.file_transactions import file_transaction
from minflux_viewer.ui.common.qt_lifecycle import gui_action


class ConversionStatusDialog(QDialog):
    stop_requested = pyqtSignal()

    def __init__(self, directory, file_count):
        super().__init__(None)
        self.setWindowTitle("MSR conversion")
        self.setProperty("keep_after_parsed_clear", True)
        self.resize(760, 280)
        self._directory = str(directory)
        self._running = True
        self._result = None
        self._started = time.monotonic()
        layout = QVBoxLayout(self)
        self.summary = QLabel(f"Converting {file_count} MSR file(s)")
        layout.addWidget(self.summary)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setFormat("%p% (estimated)")
        layout.addWidget(self.progress)
        self.stage = QLabel("Preparing conversion…")
        self.stage.setWordWrap(True)
        self.stage.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.stage.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.stage)
        self.elapsed = QLabel()
        layout.addWidget(self.elapsed)
        self.files = QTableWidget(0, 4)
        self.files.setHorizontalHeaderLabels(["File", "Status", "Outputs", "Message"])
        self.files.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        header = self.files.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header.setStretchLastSection(True)
        self.files.setColumnWidth(0, 270)
        self.files.hide()
        layout.addWidget(self.files, 1)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(5000)
        self.log.setMaximumHeight(110)
        layout.addWidget(self.log)
        actions = QHBoxLayout()
        self.stop_button = QPushButton("Request stop")
        self.stop_button.clicked.connect(self.request_stop)
        actions.addWidget(self.stop_button)
        for title, callback in (("Open output folder", self.open_output_folder), ("Save log…", self.save_log),
                                ("Technical details…", self.show_details)):
            button = QPushButton(title)
            button.clicked.connect(lambda _checked=False, call=callback: call())
            actions.addWidget(button)
            if title == "Technical details…":
                self.details_button = button
                button.setEnabled(False)
        self.close_button = QPushButton("Close")
        self.close_button.setEnabled(False)
        self.close_button.clicked.connect(self.close)
        actions.addWidget(self.close_button)
        layout.addLayout(actions)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._update_elapsed)
        self._timer.start(1000)
        self._update_elapsed()
        self.log.appendPlainText(f"Output: {self._directory}")

    def _update_elapsed(self):
        seconds = int(time.monotonic() - self._started)
        self.elapsed.setText(f"Elapsed: {seconds // 60:02d}:{seconds % 60:02d}")

    def update_progress(self, done, total, label):
        value = max(0, min(999, round(1000 * done / max(total, 1e-9))))
        self.progress.setValue(max(self.progress.value(), value))
        self.stage.setText(str(label))
        self.log.appendPlainText(f"{self.progress.value() / 10:.1f}%  {label}")

    def request_stop(self):
        if self._running:
            self.stopping()
            self.stop_requested.emit()

    def stopping(self):
        self.stop_button.setEnabled(False)
        self.stage.setText("Stopping at the next safe checkpoint; completed outputs are retained.")

    def finish(self, result, *, error=None):
        from pathlib import Path

        self._running = False
        self._timer.stop()
        self._update_elapsed()
        self._result = result
        complete = not error and not any(result.get(key, 0) for key in ("failed", "stopped", "pending"))
        if not error and not any(result.get(key, 0) for key in ("stopped", "pending")):
            self.progress.setValue(1000)
        self.progress.setFormat("%p%")
        stopped = result.get("stopped") or result.get("pending")
        self.summary.setText(f"{'Finished' if complete else 'Stopped' if stopped and not error else 'Finished with errors'}: "
                             f"{result.get('completed', 0)} completed, {result.get('failed', 0)} failed, "
                             f"{result.get('stopped', 0)} stopped, {result.get('pending', 0)} pending")
        self.stage.setText(str(error or "Results are listed below."))
        records = result.get("files") or []
        if len(records) > 2000:
            self.stage.setText(self.stage.text() + f" Showing 2,000 of {len(records)} files; Save log includes all results.")
        self.files.setVisible(bool(records))
        self.resize(760, 430 if records else 280)
        self.files.setRowCount(min(len(records), 2000))
        for row, item in enumerate(records[:2000]):
            values = (Path(item["source"]).name, item.get("status", "pending"),
                      str(len(item.get("outputs") or [])), item.get("error") or "; ".join(item.get("warnings") or []))
            for col, value in enumerate(values):
                cell = QTableWidgetItem(str(value))
                cell.setToolTip(str(item["source"]) if col == 0 else str(value))
                self.files.setItem(row, col, cell)
        self.log.appendPlainText(self.summary.text())
        if error:
            self.log.appendPlainText(str(error))
        self.stop_button.setEnabled(False)
        self.close_button.setEnabled(True)
        self.details_button.setEnabled(True)

    @gui_action("Open conversion output folder")
    def open_output_folder(self):
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(self._directory)):
            raise OSError(f"Could not open output folder: {self._directory}")

    @gui_action("Save conversion log")
    def save_log(self):
        from pathlib import Path

        filename, _ = QFileDialog.getSaveFileName(self, "Save conversion log", "msr-conversion.log", "Log files (*.log *.txt)")
        if filename:
            output = Path(filename)
            with file_transaction([output]) as staged:
                with staged[output].open("w", encoding="utf-8") as handle:
                    handle.write(self.log.toPlainText() + "\n")
                    for item in (self._result or {}).get("files", []):
                        handle.write(f"\n{item.get('status', 'pending')}: {item['source']}\n")
                        if item.get("error"):
                            handle.write(str(item["error"]) + "\n")
                        for warning in item.get("warnings") or []:
                            handle.write("Warning: " + str(warning) + "\n")
                        for entry in item.get("outputs") or []:
                            handle.write(f"  {entry.get('status', '')}: {entry['path']}\n")

    def show_details(self):
        from minflux_viewer.ui.common.modeless import show_modeless

        from .json_view_dialog import JsonViewDialog

        if self._result is not None:
            show_modeless(JsonViewDialog("Conversion technical details", self._result), self)

    def reject(self):
        if not self._running:
            super().reject()

    def done(self, result):
        if self._running:
            return
        from minflux_viewer.ui.common.modeless import close_modeless

        self._timer.stop()
        close_modeless(self)
        super().done(result)

    def closeEvent(self, event):
        if self._running:
            event.ignore()
            return
        from minflux_viewer.ui.common.modeless import close_modeless

        self._timer.stop()
        close_modeless(self)
        super().closeEvent(event)
