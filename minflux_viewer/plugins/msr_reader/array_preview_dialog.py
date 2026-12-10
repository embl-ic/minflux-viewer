'Array preview dialog'

from __future__ import annotations

import math

import numpy as np
from PyQt6.QtCore import QAbstractTableModel, Qt
from PyQt6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QLabel,
    QTableView,
    QVBoxLayout,
)

from .preview_data import MAX_COLUMNS, MAX_ROWS


class PreviewTableModel(QAbstractTableModel):
    """Virtual bounded cells; structured children are summaries, never dumps."""

    def __init__(self, array, rows, parent=None):
        super().__init__(parent)
        self.array = np.asanyarray(array)
        self.rows = min(MAX_ROWS, rows or MAX_ROWS, len(self.array) if self.array.ndim else 1)
        self.fields = (self.array.dtype.names or ())[:MAX_COLUMNS]
        self.columns = len(self.fields) if self.fields else min(MAX_COLUMNS, math.prod(self.array.shape[1:]))

    def rowCount(self, parent=None):
        return self.rows

    def columnCount(self, parent=None):
        return self.columns

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if role == Qt.ItemDataRole.DisplayRole:
            return self.fields[section] if orientation == Qt.Orientation.Horizontal and self.fields else str(section)
        return None

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or role not in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ToolTipRole):
            return None
        if self.array.dtype.kind in "SU" and self.array.dtype.itemsize > 4096:
            return f"<string: {self.array.dtype.itemsize} bytes>"
        if self.fields:
            value = self.array[index.row()][self.fields[index.column()]]
        elif self.array.ndim == 0:
            value = self.array[()]
        else:
            suffix = np.unravel_index(index.column(), self.array.shape[1:]) if self.array.ndim > 1 else ()
            value = self.array[(index.row(),) + suffix]
        if np.ma.is_masked(value):
            return "missing"
        if isinstance(value, np.ndarray):
            if value.dtype.names or value.size > 6:
                return f"<array {value.shape}, {len(value.dtype.names)} fields>" if value.dtype.names else f"<array {value.shape}>"
            return str(value.flat[:6])[:256]
        if isinstance(value, np.void):
            return "<structured record; inspect its child fields>"
        if isinstance(value, (str, bytes, int, float, bool, np.number)):
            return str(value)[:256]
        return f"<{type(value).__name__}>"


class ArrayPreviewDialog(QDialog):
    def __init__(self, title: str, array, preview_rows: int | None, parent=None, *, preview_note=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(900, 500)

        layout = QVBoxLayout(self)
        arr = np.asanyarray(array)
        total_rows = arr.shape[0] if arr.ndim else 1
        table = self.table = QTableView(self)
        model = self.model = PreviewTableModel(arr, preview_rows, table)
        note = QLabel(f"QC preview: {model.rows:,} of {total_rows:,} rows; at most {MAX_COLUMNS} columns. "
                      "Nested arrays are summarized: expand their node to inspect fields. Full data: Open/Export.")
        note.setWordWrap(True)
        if preview_note:
            note.setText(preview_note)
        layout.addWidget(note)
        table.setModel(model)
        horizontal, vertical = table.horizontalHeader(), table.verticalHeader()
        assert horizontal is not None and vertical is not None
        horizontal.setDefaultSectionSize(140)
        horizontal.setResizeContentsPrecision(100)
        vertical.setDefaultSectionSize(22)
        layout.addWidget(table)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        close_button = buttons.button(QDialogButtonBox.StandardButton.Close)
        assert close_button is not None
        close_button.clicked.connect(self.close)
        layout.addWidget(buttons)
