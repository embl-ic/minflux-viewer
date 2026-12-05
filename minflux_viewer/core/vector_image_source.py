"""SVG and PDF drawings as a pixel preview in the standalone image viewer.

Qt's own SVG and PDF image readers, which the application already ships, draw
the file onto pixels: the longer side of the drawing, or of each PDF page,
becomes :data:`PREVIEW_LONG_SIDE` pixels, on a white background. Each PDF page
is one series ("Page 3"), drawn when it is shown, so a long document is never
drawn at once.

This is a preview only. Zooming enlarges the preview's pixels, no pixel size is
given, and nothing in the drawing is measured or edited -- a vector editor or a
PDF reader does that.

The source has the same small interface as ``core.tiff_source.TiffImageSource``
(``metadata``, ``axis_size``, ``read_plane``, the series helpers, ``close``), so
the viewer needs no branch for it. Every read makes its own ``QImageReader``,
so a read in a background task shares nothing with the GUI thread.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .raster_image_source import qimage_to_array
from .tiff_source import PhysicalSize, TiffMetadata

__all__ = ["PREVIEW_LONG_SIDE", "VectorImageSource", "preview_size"]

#: Pixels along the longer side of a drawn preview (about 175 dpi for A4).
PREVIEW_LONG_SIDE = 2048


def preview_size(width: int, height: int) -> tuple[int, int]:
    """The ``(width, height)`` a drawing of *width* x *height* is drawn at."""
    scale = PREVIEW_LONG_SIDE / max(width, height)
    return max(1, round(width * scale)), max(1, round(height * scale))


class VectorImageSource:
    """An SVG drawing (one series) or a PDF document (one series per page)."""

    def __init__(self, path: str | Path, *, series_index: int = 0) -> None:
        from PyQt6.QtGui import QImageReader

        self.path = path if isinstance(path, Path) else Path(path)
        reader = QImageReader(str(self.path))
        if not reader.canRead():
            raise ValueError(f"'{self.path.name}' could not be read as a drawing: "
                             f"{reader.errorString()}")
        self._format = bytes(reader.format().data()).decode("ascii", "replace").upper()
        self._is_pdf = self._format == "PDF"
        count = max(int(reader.imageCount()), 1)
        sizes: list[tuple[int, int]] = []
        for index in range(count):
            if index and not reader.jumpToImage(index):
                raise ValueError(f"'{self.path.name}': page {index + 1} could not be read")
            size = reader.size()
            if size.width() <= 0 or size.height() <= 0:
                what = f"page {index + 1}" if self._is_pdf else "the drawing"
                raise ValueError(f"'{self.path.name}': {what} has no size to draw")
            sizes.append((int(size.width()), int(size.height())))
        self._sizes = tuple(sizes)
        self._closed = False
        self._cached: tuple[int, np.ndarray] | None = None
        self.series_index = 0
        self.set_series(series_index)
        # Draw the first page now, in the opening task: a file Qt cannot draw
        # fails here, through the open's failure path, not as an empty window.
        self.read_plane()

    # ------------------------------------------------------------------ #
    # Metadata
    # ------------------------------------------------------------------ #
    def _page_name(self, index: int) -> str:
        return f"Page {index + 1}" if self._is_pdf else self.path.stem

    def _build_metadata(self, index: int) -> TiffMetadata:
        width, height = self._sizes[index]
        out_w, out_h = preview_size(width, height)
        shape = (out_h, out_w, 3)
        unknown = PhysicalSize(None, "")
        unit = "pt" if self._is_pdf else "px"
        summary = [
            ("File", str(self.path)),
            ("Format", f"{self._format} (vector drawing)"),
        ]
        if self._is_pdf:
            summary.append(("Pages", str(len(self._sizes))))
        summary += [
            ("Drawing size", f"{width} x {height} {unit}"),
            ("Shown as", f"a {out_w} x {out_h} px preview on white; zoom enlarges its pixels"),
            ("Pixel size", "none (a drawing, shown in pixels)"),
        ]
        return TiffMetadata(
            path=self.path, series_index=index, series_count=len(self._sizes),
            axes="YXS", shape=shape, dtype="uint8", is_ome=False, is_imagej=False,
            pixel_size_x=unknown, pixel_size_y=unknown, pixel_size_z=unknown,
            channel_names=(), image_name=self._page_name(index),
            raw_summary=tuple(summary), documents=(),
        )

    # ------------------------------------------------------------------ #
    # Series = pages
    # ------------------------------------------------------------------ #
    @property
    def series_count(self) -> int:
        return len(self._sizes)

    def series_names(self) -> list[str]:
        return [self._page_name(index) for index in range(len(self._sizes))]

    def series_summaries(self) -> list[dict]:
        summaries = []
        for index, (width, height) in enumerate(self._sizes):
            out_w, out_h = preview_size(width, height)
            summaries.append({"index": index, "name": self._page_name(index),
                              "shape_str": f"{out_h} x {out_w} x 3", "dtype": "uint8"})
        return summaries

    def set_series(self, index: int) -> None:
        index = int(index)
        if not 0 <= index < len(self._sizes):
            raise IndexError(f"Image series index {index} is out of range")
        self.series_index = index
        self.metadata = self._build_metadata(index)

    def axis_size(self, axis: str) -> int:
        return self.metadata.axis_size(axis)

    def active_roi(self):
        return None

    # ------------------------------------------------------------------ #
    # Drawing
    # ------------------------------------------------------------------ #
    def read_plane(self, *, t: int = 0, c: int = 0, z: int = 0) -> np.ndarray:
        if self._closed:
            raise ValueError(f"'{self.path.name}' is closed")
        index = self.series_index
        cached = self._cached
        if cached is not None and cached[0] == index:
            return cached[1]
        plane = self._draw(index)
        self._cached = (index, plane)
        return plane

    def _draw(self, index: int) -> np.ndarray:
        from PyQt6.QtCore import QSize, Qt
        from PyQt6.QtGui import QColor, QImage, QImageReader, QPainter

        reader = QImageReader(str(self.path))
        if index and not reader.jumpToImage(index):
            raise ValueError(f"'{self.path.name}': page {index + 1} could not be read")
        out_w, out_h = preview_size(*self._sizes[index])
        reader.setScaledSize(QSize(out_w, out_h))
        reader.setBackgroundColor(QColor(Qt.GlobalColor.white))
        image = reader.read()
        if image.isNull():
            what = f"page {index + 1}" if self._is_pdf else "the drawing"
            raise ValueError(f"'{self.path.name}': {what} could not be drawn: "
                             f"{reader.errorString()}")
        if image.width() != out_w or image.height() != out_h:
            image = image.scaled(out_w, out_h)
        # Paint onto white as well: transparent parts of a drawing would
        # otherwise turn black, and black text on them would vanish.
        canvas = QImage(out_w, out_h, QImage.Format.Format_RGB888)
        canvas.fill(QColor(Qt.GlobalColor.white))
        painter = QPainter(canvas)
        painter.drawImage(0, 0, image)
        painter.end()
        return qimage_to_array(canvas, grey=False)

    def close(self) -> None:
        self._closed = True
        self._cached = None
