"""Opening named files and folders through the main window.

End to end for the user decisions of 2026-12-03: the extension first, the
content second (pre-flight, one rescue after a failure, never chained); every
decision recorded for the Console and, where the user must know, in the Log;
a dropped folder opened by its declared policy.
"""

import io
import json
import logging
import time

import numpy as np
import pytest

from minflux_viewer.core.open_resolution import LOGGER_NAME


@pytest.fixture
def window(qapp):
    from minflux_viewer.core.app_state import AppState
    from minflux_viewer.ui.main_window import MainWindow

    state = AppState()
    state.prefs.setdefault("data", {}).update({"show_data_info": False, "show_render": False})
    win = MainWindow(state)
    yield win
    win.close()
    qapp.processEvents()


def _settle(qapp, win, timeout=30.0):
    deadline = time.time() + timeout
    while time.time() < deadline and getattr(win, "_file_io_tasks", []):
        qapp.processEvents()
        time.sleep(0.02)
    qapp.processEvents()


def _log(win, level=None):
    return [event["message"] for event in win._state.log_history
            if level is None or event["level"] == level]


def _structured_npy(path, n=5):
    dtype = np.dtype([("vld", np.bool_), ("tid", np.int64), ("tim", np.float64),
                      ("itr", np.int32), ("loc", np.float64, (3,))])
    raw = np.zeros(n, dtype=dtype)
    raw["vld"] = True
    raw["tid"] = np.arange(n)
    raw["loc"][:, 0] = np.linspace(0, 4e-7, n)
    buf = io.BytesIO()
    np.save(buf, raw)
    path.write_bytes(buf.getvalue())
    return path


@pytest.fixture
def errors(monkeypatch):
    from PyQt6.QtWidgets import QMessageBox

    seen = []
    monkeypatch.setattr(QMessageBox, "critical",
                        staticmethod(lambda parent, title, text, *a: seen.append(text)))
    return seen


def test_npy_named_json_is_opened_as_numpy(qapp, window, tmp_path, caplog, errors):
    path = _structured_npy(tmp_path / "locs.json")
    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        window._route_file(str(path))
        _settle(qapp, window)
    assert errors == []
    assert len(window._state.datasets) == 1
    assert any("content is a NumPy array" in text for text in _log(window, "WARN"))
    console = [r.getMessage() for r in caplog.records if r.name == LOGGER_NAME]
    assert any("RESCUED" in line and "locs.json" in line for line in console)
    assert any("OPENED" in line and "locs.json" in line for line in console)


def test_a_failed_open_is_rescued_once_by_its_content(qapp, window, tmp_path, caplog, errors):
    """Canonical CSV text saved as .json: the JSON load fails, the content is
    a delimited table, and it opens as one -- with a WARN naming both."""
    rows = ["itr,vld,tid,tim,loc_x,loc_y,loc_z"]
    rows += [f"0,1,{i},{i * 0.1},{i * 1e-8},{i * 2e-8},0" for i in range(6)]
    path = tmp_path / "table.json"
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        window._route_file(str(path))
        _settle(qapp, window)
    assert errors == [], "the rescue must replace the error dialog"
    assert len(window._state.datasets) == 1
    assert any("could not be opened as JSON" in text and "delimited text table" in text
               for text in _log(window, "WARN"))
    console = [r.getMessage() for r in caplog.records if r.name == LOGGER_NAME]
    assert any("FAILED" in line for line in console)
    assert any("OPENED" in line for line in console)


def test_a_corrupt_file_keeps_its_own_single_error(qapp, window, tmp_path, caplog, errors):
    path = tmp_path / "broken.npy"
    path.write_bytes(_structured_npy(tmp_path / "ok.npy").read_bytes()[:40])
    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        window._route_file(str(path))
        _settle(qapp, window)
    assert len(errors) == 1                              # one dialog, the loader's own error
    assert window._state.datasets == []
    console = [r.getMessage() for r in caplog.records if r.name == LOGGER_NAME]
    assert any("FAILED" in line and "broken.npy" in line for line in console)


def test_a_macos_companion_is_reported_not_opened(qapp, window, tmp_path, errors):
    path = tmp_path / "._run.npy"
    path.write_bytes(b"\x00\x05\x16\x07\x00\x02\x00\x00Mac OS X        " + b"\x00" * 40)
    window._route_file(str(path))
    _settle(qapp, window)
    assert errors == [] and window._state.datasets == []
    assert any("macOS metadata file" in text for text in _log(window, "WARN"))


def test_a_file_without_extension_opens_by_its_content(qapp, window, tmp_path, errors):
    path = _structured_npy(tmp_path / "exported_locs")
    window._route_file(str(path))
    _settle(qapp, window)
    assert errors == [] and len(window._state.datasets) == 1
    assert any("no extension" in text for text in _log(window, "WARN"))


def test_a_png_opens_in_the_image_viewer(qapp, window, tmp_path, errors):
    from PyQt6.QtGui import QImage

    image = QImage(6, 5, QImage.Format.Format_Grayscale8)
    image.fill(40)
    path = tmp_path / "overview.png"
    assert image.save(str(path), "PNG")
    window._route_file(str(path))
    _settle(qapp, window)
    assert errors == []
    assert any(key.endswith("overview.png#img") for key in window._tiff_windows)
    for viewer in list(window._tiff_windows.values()):
        viewer.close()


def test_a_dropped_folder_opens_its_data_and_names_the_rest(qapp, window, tmp_path, caplog,
                                                            errors):
    from minflux_viewer.core.loader import load_from_mfx_array
    from minflux_viewer.core.minflux_zarr import write_minflux_zarr

    folder = tmp_path / "acquisition"
    folder.mkdir()
    _structured_npy(folder / "a.npy")
    (folder / "._a.npy").write_bytes(b"\x00\x05\x16\x07" + b"\x00" * 40)
    (folder / "overview.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 20)
    (folder / "nested").mkdir()
    _structured_npy(folder / "nested" / "deep.npy")
    raw = np.load(folder / "a.npy")
    write_minflux_zarr(load_from_mfx_array(raw, name="s", folder=str(folder)),
                       folder / "store.zarr")
    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        window._route_path(str(folder))
        _settle(qapp, window)
    assert errors == []
    names = sorted(ds.name for ds in window._state.datasets)
    assert len(names) == 2, names                 # a.npy and the store; nothing nested
    assert any("not opened (not data): overview.png" in text for text in _log(window))
    console = [r.getMessage() for r in caplog.records if r.name == LOGGER_NAME]
    assert any("SKIPPED" in line and "._a.npy" in line for line in console)
    assert any("SKIPPED" in line and "nested" in line for line in console)


def test_a_large_folder_asks_first(qapp, window, tmp_path, monkeypatch):
    from minflux_viewer.ui.controllers import file_open_controller as foc

    folder = tmp_path / "many"
    folder.mkdir()
    for index in range(21):
        _structured_npy(folder / f"{index:02d}.npy")
    asked, routed = [], []
    monkeypatch.setattr(foc, "_confirm_folder_open",
                        lambda owner, f, count: asked.append(count) or False)
    monkeypatch.setattr(window, "route_paths", routed.append)
    window._route_path(str(folder))
    assert asked == [21] and routed == []
    assert any("cancelled" in text for text in _log(window))


def _console(caplog):
    return [r.getMessage() for r in caplog.records if r.name == LOGGER_NAME]


def test_a_long_json_without_its_extension_keeps_its_content_decision(
        qapp, window, tmp_path, caplog, errors, monkeypatch):
    """Classified in the background, it still opens BY-CONTENT: the WARN comes
    once the kind is known, and a failure then would be final."""
    from minflux_viewer.core import formats
    from minflux_viewer.core.open_resolution import Outcome, plan_open
    from minflux_viewer.ui.controllers import file_open_controller as foc

    path = tmp_path / "long-record.dat"
    path.write_text(json.dumps([{"note": "x" * 70000, "vld": True, "itr": 0, "tid": 1,
                                 "loc": [1e-8, 2e-8, 0.0], "efo": 1e4, "cfr": 0.1,
                                 "dcr": 0.4}]), encoding="utf-8")
    first = plan_open(path)
    assert first.outcome is Outcome.BY_CONTENT and first.spec is formats.UNDETERMINED
    seen = []
    route = foc._run_route
    monkeypatch.setattr(foc, "_run_route", lambda owner, p, spec: (
        seen.append(foc._current_decision(owner, p)), route(owner, p, spec)))
    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        window._route_file(str(path))
        _settle(qapp, window)
    assert errors == [] and len(window._state.datasets) == 1
    assert [d.outcome for d in seen] == [Outcome.BY_CONTENT] and seen[0].content_based
    warnings = [text for text in _log(window, "WARN")
                if "long-record.dat" in text and "content" in text]
    assert len(warnings) == 1 and "the content is JSON text" in warnings[0]
    assert any("CLASSIFIED" in line for line in _console(caplog))


def _dataset(window):
    from minflux_viewer.core.dataset import build_localization_dataset

    window._state.add_dataset(build_localization_dataset(
        name="d", x_nm=np.arange(4.0), y_nm=np.arange(4.0), prefs=window._state.prefs))


def test_a_bad_filter_preset_fails_once_and_is_recorded(qapp, window, tmp_path, caplog,
                                                        errors):
    _dataset(window)
    path = tmp_path / "preset.json"
    path.write_text(json.dumps([{"apply": True, "attribute": "xnm", "min": 0, "max": 10,
                                 "min_inclusive": "bad"}]), encoding="utf-8")
    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        window._route_file(str(path))
        assert len(errors) == 1
        assert any("preset.json" in text for text in _log(window, "ERROR"))
        assert any("FAILED" in line and "preset.json" in line for line in _console(caplog))
        # Dropped on the dataset's row: the same single error, and no claim
        # that its filters were added.
        errors.clear()
        assert window._drop_filter_file(0, path)
    assert len(errors) == 1
    assert not any("Filters from" in text for text in _log(window))


def test_a_good_filter_preset_is_recorded_as_opened(qapp, window, tmp_path, caplog, errors):
    _dataset(window)
    path = tmp_path / "preset.json"
    path.write_text(json.dumps([{"apply": True, "attribute": "xnm", "min": 0, "max": 10}]),
                    encoding="utf-8")
    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        window._route_file(str(path))
    assert errors == []
    assert any("OPENED" in line and "filter preset" in line for line in _console(caplog))


def test_an_unreadable_script_goes_through_the_common_failure(qapp, window, tmp_path, caplog,
                                                              errors):
    path = tmp_path / "bad.py"
    path.write_bytes(b"x = '\xff\xfe not utf-8'\n")               # no encoding declaration
    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        window._route_file(str(path))
    assert len(errors) == 1
    assert any("Open file failed" in text and "bad.py" in text for text in _log(window, "ERROR"))
    assert any("FAILED" in line and "bad.py" in line for line in _console(caplog))


def test_unreadable_processing_metadata_and_a_failed_restore_are_recorded(
        qapp, window, tmp_path, caplog, errors):
    path = tmp_path / "run_viewer_metadata.json"
    path.write_text("not json", encoding="utf-8")
    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        window._open_metadata_sidecar(str(path))
        window._on_msr_open_failed("ours.msr", "the saved state is damaged")
    console = _console(caplog)
    assert any("FAILED" in line and path.name in line for line in console)
    assert any("FAILED" in line and "ours.msr" in line for line in console)
    assert any(path.name in text for text in _log(window, "ERROR"))
    assert len(errors) == 1                     # the restore's dialog; the recipe is Log-only


def _top_levels(kind):
    from PyQt6.QtWidgets import QApplication

    return [w for w in QApplication.topLevelWidgets() if isinstance(w, kind)]


def test_a_csv_named_xlsx_opens_after_its_workbook_read_fails(qapp, window, tmp_path, caplog,
                                                              errors):
    """Rescued as a delimited table, it is read as one -- not by the workbook
    reader again, which failed on it the first time."""
    rows = ["itr,vld,tid,tim,loc_x,loc_y,loc_z"]
    rows += [f"0,1,{i},{i * 0.1},{i * 1e-8},{i * 2e-8},0" for i in range(6)]
    path = tmp_path / "raw.xlsx"
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        window._route_file(str(path))
        _settle(qapp, window)
    assert errors == []
    assert len(window._state.datasets) == 1
    console = _console(caplog)
    assert any("RESCUED" in line and "raw.xlsx" in line for line in console)
    assert any("OPENED" in line and "raw.xlsx" in line for line in console)


def test_json_beads_named_mat_open_in_the_mbm_window(qapp, window, tmp_path, caplog, errors):
    from minflux_viewer.ui.tools.mbm_info_window import MbmInfoWindow

    path = tmp_path / "beads.mat"
    path.write_text(json.dumps([{"gri": i // 4, "xyz": [i * 1e-9, 0.0, 0.0], "tim": i * 0.1}
                                for i in range(8)]), encoding="utf-8")
    before = set(map(id, _top_levels(MbmInfoWindow)))
    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        window._route_file(str(path))
        _settle(qapp, window)
    assert errors == []
    assert any("OPENED" in line and "MBM bead table" in line for line in _console(caplog))
    for opened in [w for w in _top_levels(MbmInfoWindow) if id(w) not in before]:
        opened.close()


def test_a_json_roi_set_named_zip_opens_in_the_roi_manager(qapp, window, tmp_path, caplog,
                                                           errors):
    path = tmp_path / "rois.zip"
    path.write_text(json.dumps({"rois": [{
        "id": "r1", "name": "box", "type": "rectangle",
        "geometry": {"x": 1.0, "y": 2.0, "w": 3.0, "h": 4.0}}]}), encoding="utf-8")
    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        window._route_file(str(path))
        _settle(qapp, window)
    assert errors == []
    assert [record.name for record in window._state.rois.records] == ["box"]
    console = _console(caplog)
    assert any("RESCUED" in line and "rois.zip" in line for line in console)
    assert any("OPENED" in line and "ROI set" in line for line in console)


def test_a_filter_bound_that_is_not_a_number_fails_once_and_is_recorded(
        qapp, window, tmp_path, caplog, errors):
    _dataset(window)
    path = tmp_path / "bad-bound.json"
    path.write_text(json.dumps([{"apply": True, "attribute": "xnm", "min": "oops", "max": 10}]),
                    encoding="utf-8")
    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        window._route_file(str(path))
    assert len(errors) == 1 and "min must be a number" in errors[0]
    console = _console(caplog)
    assert any("FAILED" in line and path.name in line for line in console)
    assert not any("OPENED" in line and path.name in line for line in console)


def _external_hdf5_image(folder):
    """An 8x8 image whose pixels live in a file that does not exist: its
    metadata reads, its first plane does not."""
    h5py = pytest.importorskip("h5py")
    path = folder / "external.h5"
    with h5py.File(path, "w") as handle:
        handle.create_dataset("image", shape=(8, 8), dtype="u1",
                              external=[(str(folder / "missing-pixels.bin"), 0,
                                         h5py.h5f.UNLIMITED)])
    return path


def test_an_image_whose_pixels_cannot_be_read_fails_once_and_is_recorded(
        qapp, window, tmp_path, caplog, errors):
    """The real viewer is built and fails on its first plane: one error, a
    FAILED record, no window left behind -- and nothing to collect later."""
    import gc

    from PyQt6.QtCore import QCoreApplication, QEvent

    from minflux_viewer.ui.tools.tiff_viewer_window import TiffViewerWindow

    path = _external_hdf5_image(tmp_path)
    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        window._route_file(str(path))
        _settle(qapp, window)
    assert len(errors) == 1
    assert window._tiff_windows == {}
    console = _console(caplog)
    assert any("FAILED" in line and path.name in line for line in console)
    assert not any("OPENED" in line and path.name in line for line in console)
    for _ in range(3):
        gc.collect()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        qapp.processEvents()
    assert not [w for w in _top_levels(TiffViewerWindow) if path.name in w.windowTitle()]


@pytest.mark.qt
def test_a_viewer_that_fails_to_open_leaves_nothing_to_crash_later(tmp_path):
    """In a process of its own: the half-built viewer used to stay registered
    with pyqtgraph and was collected during later image work -- a native
    access violation that ended the process."""
    import os
    import subprocess
    import sys

    code = r"""
import gc, os, sys
from pathlib import Path

import h5py
import numpy as np
from PyQt6.QtCore import QCoreApplication, QEvent
from PyQt6.QtWidgets import QApplication

app = QApplication([])
from minflux_viewer.core.hdf5_image_source import Hdf5ImageSource
from minflux_viewer.ui.tools.tiff_viewer_window import TiffViewerWindow

folder = Path(sys.argv[1])
bad, good = folder / "external.h5", folder / "good.h5"
with h5py.File(bad, "w") as handle:
    handle.create_dataset("image", shape=(8, 8), dtype="u1",
                          external=[(str(folder / "missing.bin"), 0, h5py.h5f.UNLIMITED)])
with h5py.File(good, "w") as handle:
    handle.create_dataset("image", data=np.arange(64, dtype="u1").reshape(8, 8))

def settle():
    for _ in range(3):
        gc.collect()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        app.processEvents()

source = Hdf5ImageSource(bad)
try:
    TiffViewerWindow(source)
except Exception as exc:
    print("first plane failed:", type(exc).__name__, exc)
else:
    raise SystemExit("the viewer opened without its first plane")
source.close()
settle()
left = [w for w in QApplication.topLevelWidgets() if isinstance(w, TiffViewerWindow)]
assert not left, left
for _ in range(3):                      # later image work, where it used to crash
    viewer = TiffViewerWindow(Hdf5ImageSource(good))
    viewer.show()
    app.processEvents()
    viewer.close()
    del viewer
    settle()
print("survived")
sys.stdout.flush()
os._exit(0)
"""
    env = dict(os.environ)
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    result = subprocess.run([sys.executable, "-c", code, str(tmp_path)], capture_output=True,
                            text=True, timeout=120, env=env)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "first plane failed" in result.stdout and "survived" in result.stdout


def test_the_command_line_hands_an_unknown_extension_to_the_router(tmp_path):
    from minflux_viewer.ui.main_window import startup_paths_from_argv

    path = tmp_path / "run.data"
    path.write_text(json.dumps({"x": 1}), encoding="utf-8")
    assert startup_paths_from_argv([str(path)]) == [str(path)]
