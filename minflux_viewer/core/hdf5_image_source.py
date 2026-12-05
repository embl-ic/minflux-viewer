"""HDF5 images (``.h5`` / ``.hdf5`` / Imaris ``.ims``) for the standalone image viewer.

Viewing only, read lazily one plane at a time with h5py (already a dependency):

* **Imaris** (``.ims``, an HDF5 layout): the full-resolution image
  ``DataSet/ResolutionLevel 0/TimePoint t/Channel c/Data`` (``Z, Y, X``), its
  true size from ``DataSetInfo/Image`` (the stored arrays are padded to whole
  chunks), the voxel size from the image extents and the channel names. The
  smaller resolution levels are pyramids of the same image and are not listed.
* **Any other HDF5 file**: each numeric array of two or more dimensions whose
  last two (spatial) dimensions are at least :data:`MIN_SIDE` pixels is one
  series, named by its HDF5 path. Axes follow the TIFF reader's guess (``YX``,
  ``ZYX``, ``CZYX``, ``TCZYX``, a trailing 3/4 being colour); a pixel size is
  taken from an ``element_size_um`` attribute when there is one.

The interface is that of ``core.tiff_source.TiffImageSource``, so the viewer
needs no branch for it.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .tiff_source import MetadataDocument, PhysicalSize, TiffMetadata

__all__ = ["Hdf5ImageSource", "MIN_SIDE"]

#: Smallest spatial side for a generic HDF5 array to count as an image: a
#: localization table (N x 3) or a calibration vector is not one.
MIN_SIDE = 8
#: Datasets looked at in a generic file before the listing stops.
_MAX_DATASETS = 2000


@dataclass
class _Series:
    name: str
    axes: str
    shape: tuple[int, ...]
    dtype: str
    read: Callable[[int, int, int], np.ndarray]
    pixel_sizes: tuple[PhysicalSize, PhysicalSize, PhysicalSize]
    channel_names: tuple[str, ...] = ()
    summary: tuple[tuple[str, str], ...] = ()
    documents: tuple[MetadataDocument, ...] = ()


def _text(value) -> str:
    """An HDF5 attribute as text; Imaris stores strings as arrays of 1-byte chars."""
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    if isinstance(value, np.ndarray):
        if value.dtype.kind == "S":
            return b"".join(value.ravel().tolist()).decode("utf-8", "replace")
        if value.size == 1:
            return str(value.ravel()[0])
        return " ".join(str(v) for v in value.ravel())
    return str(value)


def _attrs_document(name: str, attrs) -> MetadataDocument | None:
    values = {str(key): _text(attrs[key]) for key in attrs.keys()}
    if not values:
        return None
    return MetadataDocument(name, "json", json.dumps(values, indent=2, ensure_ascii=False))


def _imaris_series(h5) -> list[_Series]:
    level = h5.get("DataSet/ResolutionLevel 0")
    info = h5.get("DataSetInfo/Image")
    if level is None or info is None:
        return []
    times = sorted((key for key in level.keys() if key.startswith("TimePoint ")),
                   key=lambda key: int(key.split()[-1]))
    if not times:
        return []
    channels = sorted((key for key in level[times[0]].keys() if key.startswith("Channel ")),
                      key=lambda key: int(key.split()[-1]))
    if not channels:
        return []
    first = level[times[0]][channels[0]].get("Data")
    if first is None or first.ndim != 3:
        return []
    try:
        sizes = [int(float(_text(info.attrs[axis]))) for axis in ("Z", "Y", "X")]
    except (KeyError, ValueError):
        sizes = [int(v) for v in first.shape]
    z_size, y_size, x_size = sizes
    unit = _text(info.attrs.get("Unit", b"um")) or "um"

    def extent(index: int, size: int) -> PhysicalSize:
        try:
            low = float(_text(info.attrs[f"ExtMin{index}"]))
            high = float(_text(info.attrs[f"ExtMax{index}"]))
        except (KeyError, ValueError):
            return PhysicalSize(None, "")
        return PhysicalSize(abs(high - low) / max(size, 1), unit)

    names = []
    for key in channels:
        group = h5.get(f"DataSetInfo/{key}")
        names.append(_text(group.attrs.get("Name", key.encode())) if group is not None else key)

    def read(t: int, c: int, z: int) -> np.ndarray:
        data = level[times[t]][channels[c]]["Data"]
        return np.asarray(data[z, :y_size, :x_size])

    levels = sum(1 for key in h5["DataSet"].keys() if key.startswith("ResolutionLevel "))
    documents = tuple(doc for doc in (
        _attrs_document("Imaris image", info.attrs),
        *(_attrs_document(f"Imaris {key}", h5[f"DataSetInfo/{key}"].attrs)
          for key in channels if f"DataSetInfo/{key}" in h5),
    ) if doc is not None)
    return [_Series(
        name="Imaris image", axes="TCZYX",
        shape=(len(times), len(channels), z_size, y_size, x_size),
        dtype=str(first.dtype), read=read,
        pixel_sizes=(extent(0, x_size), extent(1, y_size), extent(2, z_size)),
        channel_names=tuple(names),
        summary=(("Layout", "Imaris"),
                 ("Resolution levels", f"{levels} (the full resolution is shown)")),
        documents=documents,
    )]


def _guess_axes(shape: tuple[int, ...]) -> str | None:
    colour = shape[-1] in (3, 4) and len(shape) >= 3
    spatial = shape[-3:-1] if colour else shape[-2:]
    if len(spatial) < 2 or min(spatial) < MIN_SIDE:
        return None
    base = {2: "YX", 3: "ZYX", 4: "CZYX", 5: "TCZYX"}
    count = len(shape) - (1 if colour else 0)
    axes = base.get(count)
    if axes is None:
        return None
    return axes + ("S" if colour else "")


def _generic_series(h5) -> list[_Series]:
    import h5py

    found: list[_Series] = []
    visited = [0]

    def visit(name, item):
        visited[0] += 1
        if visited[0] > _MAX_DATASETS:
            return True                       # stop the walk
        if not isinstance(item, h5py.Dataset) or item.dtype.kind not in "biuf":
            return None
        shape = tuple(int(v) for v in item.shape)
        axes = _guess_axes(shape) if len(shape) >= 2 else None
        if axes is None:
            return None
        element = item.attrs.get("element_size_um")
        sizes = [PhysicalSize(None, "")] * 3
        if element is not None:
            values = [float(v) for v in np.ravel(element)]
            spatial = [axis for axis in axes if axis in "ZYX"]
            if len(values) == len(spatial):
                by_axis = dict(zip(spatial, values))
                sizes = [PhysicalSize(by_axis.get(axis), "um") if axis in by_axis
                         else PhysicalSize(None, "") for axis in "XYZ"]
        path = "/" + name

        def read(t: int, c: int, z: int, _path=path, _axes=axes) -> np.ndarray:
            data = h5[_path]
            index: list[int | slice] = []
            for axis in _axes:
                if axis in "YXS":
                    index.append(slice(None))
                else:
                    index.append({"T": t, "C": c, "Z": z}.get(axis, 0))
            return np.asarray(data[tuple(index)])

        doc = _attrs_document("HDF5 attributes", item.attrs)
        found.append(_Series(
            name=path, axes=axes, shape=shape, dtype=str(item.dtype), read=read,
            pixel_sizes=(sizes[0], sizes[1], sizes[2]),
            summary=(("HDF5 path", path),),
            documents=(doc,) if doc is not None else (),
        ))
        return None

    h5.visititems(visit)
    return found


class Hdf5ImageSource:
    """Lazy, plane-at-a-time HDF5 / Imaris image source."""

    def __init__(self, path: str | Path, *, series_index: int = 0) -> None:
        import h5py

        self.path = path if isinstance(path, Path) else Path(path)
        self._h5 = h5py.File(str(self.path), "r")
        opened = False
        try:
            self._series = _imaris_series(self._h5) or _generic_series(self._h5)
            if not self._series:
                raise ValueError(
                    f"'{self.path.name}' is an HDF5 file but holds no image: no numeric "
                    f"array with two or more dimensions of at least {MIN_SIDE} pixels.")
            self.set_series(series_index)
            opened = True
        finally:
            if not opened:                          # never leave the file handle open
                self.close()

    def close(self) -> None:
        try:
            self._h5.close()
        except OSError:
            import logging

            logging.getLogger(__name__).exception("Could not close HDF5 source")

    @property
    def series_count(self) -> int:
        return len(self._series)

    def series_names(self) -> list[str]:
        return [series.name for series in self._series]

    def series_summaries(self) -> list[dict]:
        return [{"index": index, "name": series.name,
                 "shape_str": " x ".join(str(v) for v in series.shape),
                 "dtype": series.dtype}
                for index, series in enumerate(self._series)]

    def set_series(self, index: int) -> None:
        index = int(index)
        if not 0 <= index < len(self._series):
            raise IndexError(f"HDF5 image series index {index} is out of range")
        self.series_index = index
        self._current = self._series[index]
        self.metadata = self._build_metadata()

    def _build_metadata(self) -> TiffMetadata:
        series = self._current
        px, py, pz = series.pixel_sizes
        summary = [
            ("File", str(self.path)),
            ("Series", f"{self.series_index + 1} / {len(self._series)}"),
            ("Image name", series.name),
            ("Axes", series.axes),
            ("Shape", " x ".join(str(v) for v in series.shape)),
            ("dtype", series.dtype),
            ("Pixel size X", px.display()),
            ("Pixel size Y", py.display()),
            ("Pixel size Z", pz.display()),
            *series.summary,
        ]
        if series.channel_names:
            summary.append(("Channels", ", ".join(series.channel_names)))
        return TiffMetadata(
            path=self.path, series_index=self.series_index,
            series_count=len(self._series), axes=series.axes, shape=series.shape,
            dtype=series.dtype, is_ome=False, is_imagej=False,
            pixel_size_x=px, pixel_size_y=py, pixel_size_z=pz,
            channel_names=series.channel_names, image_name=series.name,
            raw_summary=tuple(summary), documents=series.documents,
        )

    def axis_size(self, axis: str) -> int:
        return self.metadata.axis_size(axis)

    def active_roi(self):
        return None

    def read_plane(self, *, t: int = 0, c: int = 0, z: int = 0) -> np.ndarray:
        clip = {axis: int(np.clip(value, 0, self.axis_size(axis) - 1))
                for axis, value in (("T", t), ("C", c), ("Z", z))}
        plane = self._current.read(clip["T"], clip["C"], clip["Z"])
        return np.asarray(plane)
