"""Display-order indices and palette-aware file bands for Reader trees."""
from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QPalette
from PyQt6.QtWidgets import QHeaderView, QTreeWidget

SOURCE_INDEX_ROLE = int(Qt.ItemDataRole.UserRole) + 71


def index_column(tree, column):
    tree.setColumnCount(max(tree.columnCount(), column + 1))
    tree.headerItem().setText(column, "#")
    tree.headerItem().setToolTip(column, "Display order, updated after adding, removing or moving files. Folder rows show a range.")
    header = tree.header()
    header.moveSection(header.visualIndex(column), 0)
    header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)


class FileBandTree(QTreeWidget):
    """Shade complete file groups without setting a role on every child node."""

    def file_band(self, index):
        return None

    def band_color(self, number, palette):
        base = palette.color(QPalette.ColorRole.Base)
        if number % 2 == 0:
            return base
        alternate = palette.color(QPalette.ColorRole.AlternateBase)
        if sum(abs(a - b) for a, b in zip(base.getRgb()[:3], alternate.getRgb()[:3])) >= 30:
            return alternate
        text = palette.color(QPalette.ColorRole.Text)
        return QColor(*(round(a * 0.94 + b * 0.06) for a, b in zip(base.getRgb()[:3], text.getRgb()[:3])))

    def drawRow(self, painter, option, index):
        number = self.file_band(index)
        if number is not None:
            painter.fillRect(option.rect, self.band_color(number, option.palette))
        super().drawRow(painter, option, index)
