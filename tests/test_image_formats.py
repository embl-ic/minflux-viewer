"""PNG/JPEG/... and HDF5/Imaris images in the standalone image viewer.

Viewing only (user decision 2026-12-03): these files are recognised and shown
with the existing viewer; processing belongs in Fiji or napari.
"""

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")


def _ims_text(value) -> np.ndarray:
    """Imaris stores attribute strings as arrays of one-byte characters."""
    return np.array([bytes([c]) for c in str(value).encode()], dtype="S1")


def _write_ims(path, *, t=2, c=2, z=3, y=10, x=12, pad=4):
    """A minimal Imaris file: padded chunks, true size and extents in DataSetInfo."""
    with h5py.File(path, "w") as h5:
        for ti in range(t):
            for ci in range(c):
                data = np.zeros((z, y + pad, x + pad), dtype=np.uint16)
                for zi in range(z):
                    data[zi, :y, :x] = 100 * ti + 10 * ci + zi + 1
                group = h5.require_group(f"DataSet/ResolutionLevel 0/TimePoint {ti}/Channel {ci}")
                group.create_dataset("Data", data=data)
        h5.require_group("DataSet/ResolutionLevel 1")
        info = h5.require_group("DataSetInfo/Image")
        for key, value in {"X": x, "Y": y, "Z": z, "Unit": "um",
                           "ExtMin0": 0, "ExtMax0": x * 0.1,
                           "ExtMin1": 0, "ExtMax1": y * 0.1,
                           "ExtMin2": 0, "ExtMax2": z * 0.5}.items():
            info.attrs[key] = _ims_text(value)
        for ci in range(c):
            h5.require_group(f"DataSetInfo/Channel {ci}").attrs["Name"] = _ims_text(f"ch{ci}")


def test_imaris_full_resolution_with_true_size_channels_and_voxel_size(tmp_path):
    from minflux_viewer.core.hdf5_image_source import Hdf5ImageSource

    path = tmp_path / "cells.ims"
    _write_ims(path)
    source = Hdf5ImageSource(path)
    try:
        meta = source.metadata
        assert meta.axes == "TCZYX" and meta.shape == (2, 2, 3, 10, 12)
        assert meta.channel_names == ("ch0", "ch1")
        assert meta.pixel_size_x_nm == pytest.approx(100.0)
        assert meta.pixel_size_z.nm == pytest.approx(500.0)
        plane = source.read_plane(t=1, c=1, z=2)
        assert plane.shape == (10, 12)                  # the chunk padding is cut
        assert np.all(plane == 100 + 10 + 3)
        assert source.series_count == 1
        assert ("Resolution levels", "2 (the full resolution is shown)") in meta.raw_summary
    finally:
        source.close()


def test_generic_hdf5_lists_image_arrays_and_skips_tables(tmp_path):
    from minflux_viewer.core.hdf5_image_source import Hdf5ImageSource

    path = tmp_path / "export.h5"
    with h5py.File(path, "w") as h5:
        stack = h5.create_dataset("raw/stack", data=np.arange(3 * 16 * 20).reshape(3, 16, 20))
        stack.attrs["element_size_um"] = [0.5, 0.1, 0.1]
        h5.create_dataset("localizations", data=np.zeros((500, 3)))     # a table
        h5.create_dataset("calibration", data=np.zeros(10))
        h5.create_dataset("rgb", data=np.zeros((16, 16, 3), dtype=np.uint8))
    source = Hdf5ImageSource(path)
    try:
        assert source.series_names() == ["/raw/stack", "/rgb"]
        assert source.metadata.axes == "ZYX"
        assert source.metadata.pixel_size_y_nm == pytest.approx(100.0)
        assert np.array_equal(source.read_plane(z=1), np.arange(320, 640).reshape(16, 20))
        source.set_series(1)
        assert source.metadata.axes == "YXS"
        assert source.read_plane().shape == (16, 16, 3)
    finally:
        source.close()


def test_an_hdf5_file_without_an_image_says_so(tmp_path):
    from minflux_viewer.core.hdf5_image_source import Hdf5ImageSource

    path = tmp_path / "table.h5"
    with h5py.File(path, "w") as h5:
        h5.create_dataset("localizations", data=np.zeros((500, 3)))
    with pytest.raises(ValueError, match="holds no image"):
        Hdf5ImageSource(path)


def _save_qimage(path, array, fmt):
    from PyQt6.QtGui import QImage

    height, width = array.shape[:2]
    if array.ndim == 2 and array.dtype == np.uint16:
        image = QImage(array.tobytes(), width, height, 2 * width, QImage.Format.Format_Grayscale16)
    elif array.ndim == 2:
        image = QImage(array.tobytes(), width, height, width, QImage.Format.Format_Grayscale8)
    else:
        image = QImage(array.tobytes(), width, height, 3 * width, QImage.Format.Format_RGB888)
    assert image.copy().save(str(path), fmt)


def test_a_16_bit_png_keeps_its_16_bits(tmp_path):
    from minflux_viewer.core.raster_image_source import RasterImageSource

    array = (np.arange(6 * 7, dtype=np.uint16).reshape(6, 7) * 1000)
    path = tmp_path / "deep.png"
    _save_qimage(path, array, "PNG")
    source = RasterImageSource(path)
    try:
        assert source.metadata.axes == "YX" and source.metadata.dtype == "uint16"
        assert np.array_equal(source.read_plane(), array)
        assert source.metadata.pixel_size_x.value is None      # pixels, not a sample size
    finally:
        source.close()


def test_colour_stays_colour_and_rows_lose_their_padding(tmp_path):
    from minflux_viewer.core.raster_image_source import RasterImageSource

    # 5 px wide x 3 bytes = 15 bytes, which Qt pads to 16 per row.
    array = np.zeros((4, 5, 3), dtype=np.uint8)
    array[..., 0] = 200
    array[1, 2] = (10, 20, 30)
    path = tmp_path / "colour.bmp"
    _save_qimage(path, array, "BMP")
    plane = RasterImageSource(path).read_plane()
    assert plane.shape == (4, 5, 3) and plane.dtype == np.uint8
    assert np.array_equal(plane, array)


def test_an_unreadable_image_raises_with_qts_reason(tmp_path):
    from minflux_viewer.core.raster_image_source import RasterImageSource

    path = tmp_path / "broken.png"
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 10)
    with pytest.raises(ValueError, match="could not be read as an image"):
        RasterImageSource(path)


def _write_pdf(path, pages):
    """A minimal PDF: each page ``(width, height, (r, g, b))`` fills its
    lower-left quarter with that colour (0-1 values); the rest is unpainted."""
    objects = {1: b"<< /Type /Catalog /Pages 2 0 R >>"}
    kids = []
    for index, (width, height, rgb) in enumerate(pages):
        page, content = 3 + 2 * index, 4 + 2 * index
        kids.append(f"{page} 0 R")
        stream = (f"{rgb[0]} {rgb[1]} {rgb[2]} rg 0 0 {width / 2} {height / 2} re f"
                  ).encode()
        objects[page] = (f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width} {height}] "
                         f"/Contents {content} 0 R >>").encode()
        objects[content] = (b"<< /Length %d >>\nstream\n" % len(stream)
                            + stream + b"\nendstream")
    objects[2] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(pages)} >>".encode()
    out = bytearray(b"%PDF-1.4\n")
    offsets = {}
    for number in sorted(objects):
        offsets[number] = len(out)
        out += b"%d 0 obj\n" % number + objects[number] + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for number in sorted(objects):
        out += b"%010d 00000 n \n" % offsets[number]
    out += (b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n"
            % (len(objects) + 1, xref))
    path.write_bytes(bytes(out))


def test_an_svg_is_drawn_on_white_at_the_preview_size(tmp_path):
    from minflux_viewer.core.vector_image_source import PREVIEW_LONG_SIDE, VectorImageSource

    path = tmp_path / "figure.svg"
    path.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="200" height="100" '
                    'viewBox="0 0 200 100"><rect width="100" height="100" '
                    'fill="rgb(200,30,30)"/></svg>', encoding="utf-8")
    source = VectorImageSource(path)
    try:
        plane = source.read_plane()
        assert plane.shape == (PREVIEW_LONG_SIDE // 2, PREVIEW_LONG_SIDE, 3)
        assert source.metadata.shape == plane.shape and source.series_count == 1
        assert tuple(plane[10, 10]) == (200, 30, 30)
        assert tuple(plane[500, PREVIEW_LONG_SIDE - 10]) == (255, 255, 255)   # not black
        assert source.metadata.pixel_size_x.value is None
    finally:
        source.close()


def test_pdf_pages_are_series_drawn_when_shown(tmp_path):
    from minflux_viewer.core.vector_image_source import VectorImageSource, preview_size

    path = tmp_path / "doc.pdf"
    _write_pdf(path, [(300, 200, (0, 0, 1)), (100, 400, (0, 0, 0))])
    source = VectorImageSource(path)
    try:
        assert source.series_names() == ["Page 1", "Page 2"]
        width, height = preview_size(300, 200)
        assert source.metadata.shape == (height, width, 3)
        page = source.read_plane()
        assert tuple(page[height - 10, 10]) == (0, 0, 255)       # PDF y runs upwards
        assert tuple(page[10, width - 10]) == (255, 255, 255)
        source.set_series(1)
        assert source.metadata.image_name == "Page 2"
        width, height = preview_size(100, 400)
        page = source.read_plane()
        # An all-grey page stays RGB: its shape was promised before drawing.
        assert page.shape == (height, width, 3) == source.metadata.shape
        assert tuple(page[height - 10, 10]) == (0, 0, 0)
    finally:
        source.close()


def test_a_drawing_qt_cannot_read_fails_when_opened(tmp_path):
    from minflux_viewer.core.vector_image_source import VectorImageSource

    path = tmp_path / "broken.pdf"
    path.write_bytes(b"%PDF-1.4\nnot a document\n")
    with pytest.raises(ValueError, match="broken.pdf"):
        VectorImageSource(path)


def test_a_colour_z_projection_is_an_average(tmp_path):
    """A sum of RGB planes leaves the 8-bit range and would display white."""
    from types import SimpleNamespace

    from minflux_viewer.ui.tools.tiff_viewer_window import _sum_z_planes

    planes = [np.full((2, 2, 3), value, dtype=np.uint8) for value in (100, 200, 240)]
    source = SimpleNamespace(read_plane=lambda t, c, z: planes[z])
    result = _sum_z_planes(source, t=0, c=0, z_start=0, z_stop=2)
    assert result.dtype == np.uint8 and np.all(result == 180)


# --------------------------------------------------------------------------- #
# Shown in the viewer
# --------------------------------------------------------------------------- #
def test_the_viewer_shows_an_imaris_stack_on_its_whole_z_range(qapp, tmp_path):
    from minflux_viewer.core.hdf5_image_source import Hdf5ImageSource
    from minflux_viewer.ui.tools.tiff_viewer_window import TiffViewerWindow

    path = tmp_path / "cells.ims"
    _write_ims(path)
    window = TiffViewerWindow(Hdf5ImageSource(path))
    try:
        assert window._z_range_values == (1, 3)
        assert window._z_value.text() == "1-3 / 3"
        # T=1, C=1, Z summed: 1 + 2 + 3 per pixel.
        assert np.all(window._plane == 6)
        assert not window._c_spin.isHidden()
    finally:
        window.close()
        qapp.processEvents()


def test_the_viewer_shows_a_png(qapp, tmp_path):
    from minflux_viewer.core.raster_image_source import RasterImageSource
    from minflux_viewer.ui.tools.tiff_viewer_window import TiffViewerWindow

    path = tmp_path / "flat.png"
    _save_qimage(path, np.full((8, 9), 77, dtype=np.uint8), "PNG")
    window = TiffViewerWindow(RasterImageSource(path))
    try:
        assert window._plane.shape == (8, 9)
        assert window._z_controls.isHidden()
    finally:
        window.close()
        qapp.processEvents()


def test_the_viewer_shows_8_bit_colour_as_stored(qapp, tmp_path):
    """The view's default levels (0, 1) drew every non-black pixel white."""
    from minflux_viewer.core.raster_image_source import RasterImageSource
    from minflux_viewer.ui.tools.tiff_viewer_window import TiffViewerWindow

    array = np.full((6, 7, 3), 240, dtype=np.uint8)
    array[2, 3] = (10, 120, 200)
    path = tmp_path / "figure.png"
    _save_qimage(path, array, "PNG")
    window = TiffViewerWindow(RasterImageSource(path))
    try:
        item = window._image_view.imageItem
        assert list(item.levels) == [0.0, 255.0]
        item.render()
        assert item.qimage.pixelColor(3, 2).getRgb()[:3] == (10, 120, 200)
        assert item.qimage.pixelColor(0, 0).getRgb()[:3] == (240, 240, 240)
    finally:
        window.close()
        qapp.processEvents()


def test_deeper_colour_is_stretched_over_one_range():
    from minflux_viewer.ui.tools.tiff_viewer_window import TiffViewerWindow

    plane = np.zeros((2, 2, 4), dtype=np.uint16)
    plane[..., :3] = [[[100, 200, 4000]]]
    plane[..., 3] = 65535                              # alpha is not colour
    assert TiffViewerWindow._color_levels(plane) == (100.0, 4000.0)
    flat = np.full((2, 2, 3), np.nan, dtype=np.float32)
    assert TiffViewerWindow._color_levels(flat) == (0.0, 1.0)


@pytest.mark.parametrize("dtype, rgb, alpha", [
    (np.uint16, (1000, 2000, 3000), 32768),
    (np.float32, (0.2, 0.4, 0.6), 0.5),
])
def test_deep_and_float_rgba_keep_their_transparency_on_screen(qapp, tmp_path, dtype, rgb,
                                                               alpha):
    """The colour is stretched; alpha keeps its own meaning (half stays half)."""
    from minflux_viewer.core.hdf5_image_source import Hdf5ImageSource
    from minflux_viewer.ui.tools.tiff_viewer_window import TiffViewerWindow

    plane = np.zeros((8, 8, 4), dtype=dtype)
    plane[:] = [*rgb, alpha]
    plane[0, 0, :3] = [2 * value for value in rgb]       # a range to stretch over
    path = tmp_path / "rgba.h5"
    with h5py.File(path, "w") as h5:
        h5.create_dataset("rgba", data=plane)
    window = TiffViewerWindow(Hdf5ImageSource(path))
    try:
        item = window._image_view.getImageItem()
        item.render()
        assert item.qimage.pixelColor(1, 1).alpha() == pytest.approx(128, abs=1)
        assert item.qimage.pixelColor(0, 0).alpha() == pytest.approx(128, abs=1)
    finally:
        window.close()
        qapp.processEvents()


def test_grey_pixels_with_transparency_keep_their_alpha(qapp):
    """``isGrayscale`` ignores alpha; one grey channel would make them opaque."""
    from PyQt6.QtGui import QColor, QImage

    from minflux_viewer.core.raster_image_source import qimage_to_array

    image = QImage(3, 2, QImage.Format.Format_RGBA8888)
    image.fill(QColor(80, 80, 80, 128))
    array = qimage_to_array(image)
    assert array.shape == (2, 3, 4)
    assert np.all(array[..., :3] == 80) and np.all(array[..., 3] == 128)
    image.fill(QColor(80, 80, 80, 255))                   # opaque grey is one channel
    array = qimage_to_array(image)
    assert array.shape == (2, 3) and np.all(array == 80)


def test_the_viewer_pages_through_a_pdf(qtbot, tmp_path):
    from minflux_viewer.core.vector_image_source import VectorImageSource
    from minflux_viewer.ui.tools.tiff_viewer_window import TiffViewerWindow

    path = tmp_path / "doc.pdf"
    _write_pdf(path, [(300, 200, (1, 0, 0)), (200, 300, (0, 1, 0))])
    window = TiffViewerWindow(VectorImageSource(path))
    qtbot.addWidget(window)
    assert window._series_combo.count() == 2 and window._series_combo.isEnabled()
    assert window._plane.shape[1] > window._plane.shape[0]              # landscape
    window.set_series_index(1)
    # A page this size is read in the background once the window is open.
    qtbot.waitUntil(lambda: window._plane_task is None
                    and window._plane.shape[0] > window._plane.shape[1], timeout=5000)
    assert list(window._image_view.imageItem.levels) == [0.0, 255.0]
    assert window.windowTitle().endswith("Page 2")
