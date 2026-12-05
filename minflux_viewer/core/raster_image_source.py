"""PNG / JPEG / BMP / GIF / WebP images for the standalone image viewer.

Read with Qt's own image reader (``QImageReader``), which the application
already ships, so no imaging library is added. One image is one plane: grey or
colour, 8 or 16 bit (a 16-bit PNG keeps its 16 bits). Nothing more is meant --
processing and measuring belong in Fiji or napari.

No pixel size is taken from these files: their resolution tags (PNG ``pHYs``,
JPEG density) describe printing, not the sample, so the viewer shows pixels.

The source has the same small interface as ``core.tiff_source.TiffImageSource``
(``metadata``, ``axis_size``, ``read_plane``, the series helpers, ``close``), so
the viewer needs no branch for it. ``QImageReader`` needs no application
object, so this runs in a background task like the TIFF reader.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .tiff_source import MetadataDocument, PhysicalSize, TiffMetadata

__all__ = ["RasterImageSource", "qimage_to_array"]


def qimage_to_array(image, *, grey: bool = True) -> np.ndarray:
    """A ``QImage`` as ``(Y, X)`` grey or ``(Y, X, 3|4)`` colour, 8 or 16 bit.

    Grey stays one channel, an opaque colour image drops its alpha, and the
    row padding Qt keeps (``bytesPerLine``) is removed. The result is a copy.
    Grey pixels with transparency stay ``(Y, X, 4)``: ``isGrayscale`` looks at
    R, G and B only, and one grey channel would make them opaque.
    ``grey=False`` keeps a colour image whose pixels happen to be grey as
    colour, for a caller that promised its shape before reading.
    """
    from PyQt6.QtGui import QImage

    F = QImage.Format
    fmt = image.format()
    sixteen = fmt in (F.Format_Grayscale16, F.Format_RGBA64, F.Format_RGBX64,
                      F.Format_RGBA64_Premultiplied)
    grey_pixels = False
    if fmt in (F.Format_Grayscale8, F.Format_Grayscale16):
        pass
    elif grey and image.isGrayscale() and not image.hasAlphaChannel():
        image = image.convertToFormat(F.Format_Grayscale16 if sixteen else F.Format_Grayscale8)
    else:
        # A grey image with an alpha channel is decided below, once its
        # alpha is known to be opaque or not.
        grey_pixels = grey and image.isGrayscale()
        image = image.convertToFormat(F.Format_RGBA64 if sixteen else F.Format_RGBA8888)
    fmt = image.format()
    channels = 1 if fmt in (F.Format_Grayscale8, F.Format_Grayscale16) else 4
    dtype = np.dtype(np.uint16 if fmt in (F.Format_Grayscale16, F.Format_RGBA64) else np.uint8)
    width, height = image.width(), image.height()
    bits = image.constBits()
    bits.setsize(image.sizeInBytes())
    rows = np.frombuffer(bits, dtype=np.uint8).reshape(height, image.bytesPerLine())
    row_bytes = width * channels * dtype.itemsize
    array = np.ascontiguousarray(rows[:, :row_bytes]).view(dtype).reshape(height, width, channels)
    if channels == 1:
        return array[:, :, 0].copy()
    opaque = 65535 if dtype.itemsize == 2 else 255
    if np.all(array[:, :, 3] == opaque):
        # Opaque: grey pixels need one channel (R = G = B), colour three.
        return array[:, :, 0].copy() if grey_pixels else array[:, :, :3].copy()
    return array.copy()


class RasterImageSource:
    """One PNG/JPEG/BMP/GIF/WebP image as a single-series, single-plane source."""

    def __init__(self, path: str | Path, *, series_index: int = 0) -> None:
        from PyQt6.QtGui import QImageReader

        self.path = path if isinstance(path, Path) else Path(path)
        if series_index != 0:
            raise IndexError(f"Image series index {series_index} is out of range")
        reader = QImageReader(str(self.path))
        image = reader.read()
        if image.isNull():
            raise ValueError(f"'{self.path.name}' could not be read as an image: "
                             f"{reader.errorString()}")
        self.series_index = 0
        self._format = bytes(reader.format().data()).decode("ascii", "replace").upper() or "image"
        self._frames = int(reader.imageCount())
        self._plane: np.ndarray | None = qimage_to_array(image)
        texts = {str(key): str(image.text(key)) for key in image.textKeys()}
        self.metadata = self._build_metadata(self._plane, texts)

    def _build_metadata(self, plane: np.ndarray, texts: dict[str, str]) -> TiffMetadata:
        axes = "YX" if plane.ndim == 2 else "YXS"
        unknown = PhysicalSize(None, "")
        summary = [
            ("File", str(self.path)),
            ("Format", self._format),
            ("Axes", axes),
            ("Shape", " x ".join(str(v) for v in plane.shape)),
            ("dtype", str(plane.dtype)),
            ("Pixel size", "not recorded (shown in pixels)"),
        ]
        if self._frames > 1:
            summary.append(("Frames", f"{self._frames} (the first is shown)"))
        documents: tuple[MetadataDocument, ...] = ()
        if texts:
            documents = (MetadataDocument("Image text", "json",
                                          json.dumps(texts, indent=2, ensure_ascii=False)),)
        return TiffMetadata(
            path=self.path, series_index=0, series_count=1, axes=axes,
            shape=tuple(int(v) for v in plane.shape), dtype=str(plane.dtype),
            is_ome=False, is_imagej=False, pixel_size_x=unknown, pixel_size_y=unknown,
            pixel_size_z=unknown, channel_names=(), image_name=self.path.stem,
            raw_summary=tuple(summary), documents=documents,
        )

    @property
    def series_count(self) -> int:
        return 1

    def series_names(self) -> list[str]:
        return [self.path.stem]

    def series_summaries(self) -> list[dict]:
        return [{"index": 0, "name": self.path.stem,
                 "shape_str": " x ".join(str(v) for v in self.metadata.shape),
                 "dtype": self.metadata.dtype}]

    def set_series(self, index: int) -> None:
        if int(index) != 0:
            raise IndexError(f"Image series index {index} is out of range")

    def axis_size(self, axis: str) -> int:
        return self.metadata.axis_size(axis)

    def active_roi(self):
        return None

    def read_plane(self, *, t: int = 0, c: int = 0, z: int = 0) -> np.ndarray:
        if self._plane is None:
            raise ValueError(f"'{self.path.name}' is closed")
        return self._plane

    def close(self) -> None:
        self._plane = None
