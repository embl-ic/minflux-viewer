"""Reader inspection stays bounded and leaves the application event loop free."""
import threading

import numpy as np
import pytest
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import QTreeWidgetItem

from minflux_viewer.plugins.msr_reader.array_preview_dialog import ArrayPreviewDialog
from minflux_viewer.plugins.msr_reader.plot_window import PlotWindow
from tests import test_msr_workspace as fixtures

acquisition_file = fixtures.acquisition_file
workspace = fixtures.workspace


def _mfx(dialog):
    dataset = dialog.tree.topLevelItem(0).child(0)
    return next(dataset.child(i) for i in range(dataset.childCount()) if dataset.child(i).text(0) == "mfx")


def test_large_structured_parent_uses_virtual_summaries(qtbot):
    src = np.zeros(150000, dtype=[("itr", [("loc", "f8", (3,))], (11,)), ("tid", "i4")])
    dialog = ArrayPreviewDialog("Parent", src, None)
    qtbot.addWidget(dialog)
    assert dialog.model.rowCount() == 2000 and dialog.model.columnCount() == 2
    assert dialog.model.data(dialog.model.index(0, 0)) == "<array (11,), 1 fields>"
    assert dialog.model.data(dialog.model.index(0, 1)) == "0"
    dialog.close()


def test_parent_preview_is_not_recursive_and_plot_explains_field_choice(workspace, qtbot, monkeypatch):
    dialog, state = workspace
    dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
    dialog.tree.setCurrentItem(_mfx(dialog))
    dialog.preview_all_rows_check.setChecked(True)
    windows = []
    monkeypatch.setattr(dialog, "_show_child_dialog", windows.append)
    dialog._ctx_preview()
    qtbot.waitUntil(lambda: dialog._preview_task is None, timeout=10000)
    assert len(windows) == 1 and isinstance(windows[0], ArrayPreviewDialog)
    qtbot.addWidget(windows[0])
    windows[0].close()
    plots = []
    monkeypatch.setattr(dialog, "_plot_data", lambda *args: plots.append(args))
    dialog._ctx_plot()
    qtbot.waitUntil(lambda: dialog._preview_task is None, timeout=10000)
    assert plots == [] and "structured record" in dialog._status.text()
    assert state.datasets == []


@pytest.mark.parametrize("close", [False, True])
def test_preview_worker_keeps_gui_live_and_stop_discards_result(workspace, qtbot, monkeypatch, close):
    from minflux_viewer.plugins.msr_reader import preview_data
    dialog, state = workspace
    dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
    dialog.tree.setCurrentItem(_mfx(dialog))
    entered, release = threading.Event(), threading.Event()
    threads = []
    original = preview_data.prepare_array
    def slow(*args, **kwargs):
        threads.append(threading.get_ident())
        entered.set()
        assert release.wait(5)
        return original(*args, **kwargs)
    monkeypatch.setattr(preview_data, "prepare_array", slow)
    shown = []
    monkeypatch.setattr(dialog, "_show_child_dialog", shown.append)
    heartbeat = []
    timer = QTimer(dialog)
    timer.timeout.connect(lambda: heartbeat.append(True))
    timer.start(5)
    try:
        dialog._ctx_preview()
        qtbot.waitUntil(entered.is_set)
        qtbot.waitUntil(lambda: len(heartbeat) >= 2)
        assert threads == [threads[0]] and threads[0] != threading.get_ident()
        if close:
            dialog.close()
        else:
            dialog._stop_conversion()
        release.set()
        qtbot.waitUntil(lambda: dialog._preview_task is None, timeout=10000)
        qtbot.wait(30)
        assert shown == [] and state.datasets == []
        if not close:
            assert dialog.tree.isEnabled()
    finally:
        release.set()
        timer.stop()


def test_too_many_selected_arrays_do_not_start_work(workspace):
    dialog, _state = workspace
    dialog.tree.clearSelection()
    parent = _mfx(dialog)
    for i in range(9):
        item = QTreeWidgetItem([str(i), "field"])
        parent.addChild(item)
        dialog.nodeinfo[dialog._item_id(item)] = {"type": "field"}
        item.setSelected(True)
    dialog._ctx_preview()
    assert dialog._preview_task is None
    assert "one to 8" in dialog._status.text()


@pytest.mark.parametrize("change", ["iteration", "selection", "revision", "parsed identity"])
def test_stale_native_preview_delivery_is_discarded(workspace, monkeypatch, change):
    from pathlib import Path

    from minflux_viewer.ui.common import background_tasks

    dialog, _state = workspace
    dialog.tree.setCurrentItem(_mfx(dialog))
    queued, shown = [], []
    monkeypatch.setattr(background_tasks, "shared_thread_pool", lambda _name: type("Pool", (), {"start": lambda _self, task: queued.append(task)})())
    monkeypatch.setattr(dialog, "_show_child_dialog", shown.append)
    dialog._ctx_preview()
    assert len(queued) == 1
    if change == "iteration":
        dialog._array_iteration.setCurrentIndex(1)
    elif change == "selection":
        dialog.tree.clearSelection()
    elif change == "revision":
        with Path(dialog._current_path).open("ab") as stream:
            stream.write(b"external change")
    else:
        dialog._store_parse_result(dict(dialog.parsed))
    queued[0].run()
    assert shown == [] and "discarded" in dialog._status.text()
    assert dialog._preview_task is None


def test_plot_all_rows_and_columns_and_overlays_have_hard_limits(qtbot):
    src = np.zeros((100000, 30))
    win = PlotWindow(src, mode="histogram")
    qtbot.addWidget(win)
    assert win._datasets[0]["series"].shape == (20000, 8)
    assert len(win.plot.listDataItems()) == 8
    for _ in range(7):
        win.add_data(src, "layer", redraw=False)
    assert not win.can_overlay(src)[0]
    with pytest.raises(ValueError, match="at most 8"):
        win.add_data(src, "overflow")
    win.close()


@pytest.mark.parametrize("rows", [1, 2, 3])
def test_reader_plot_rows_are_events_even_for_tiny_inputs(qtbot, rows):
    src = np.arange(rows * 8).reshape(rows, 8)
    win = PlotWindow(src, rows_are_points=True)
    qtbot.addWidget(win)
    np.testing.assert_array_equal(win._datasets[0]["series"], src)
    win.close()


def test_metadata_display_is_bounded_but_copy_is_complete(qtbot):
    from PyQt6.QtWidgets import QApplication

    from minflux_viewer.plugins.msr_reader.json_view_dialog import JsonViewDialog
    data = {"large": list(range(5000)), "tail": "complete"}
    win = JsonViewDialog("Metadata", data)
    qtbot.addWidget(win)
    assert len(win._sample["large"]) < 5000
    win._copy_btn.click()
    qtbot.waitUntil(lambda: win._copy_task is None, timeout=10000)
    import json
    assert json.loads(QApplication.clipboard().text()) == data
    win.close()


def test_obf_first_small_plane_is_loaded_on_worker(qtbot, tmp_path, monkeypatch):
    import tifffile

    from minflux_viewer.core import obf_image_source
    from minflux_viewer.core.tiff_source import TiffImageSource
    from minflux_viewer.ui.tools.tiff_viewer_window import TiffViewerWindow
    path = tmp_path / "small.tif"
    tifffile.imwrite(path, np.zeros((4, 4), dtype="uint8"))
    source = TiffImageSource(path)
    monkeypatch.setattr(obf_image_source, "ObfImageSource", TiffImageSource)
    original = source.read_plane
    entered, release = threading.Event(), threading.Event()
    threads = []
    def slow(**kwargs):
        threads.append(threading.get_ident())
        entered.set()
        assert release.wait(5)
        return original(**kwargs)
    monkeypatch.setattr(source, "read_plane", slow)
    try:
        win = TiffViewerWindow(source)
        qtbot.addWidget(win)
        qtbot.waitUntil(entered.is_set)
        assert win._plane_task is not None and threads[0] != threading.get_ident()
        release.set()
        qtbot.waitUntil(lambda: win._plane_task is None, timeout=10000)
        assert win._plane.shape == (4, 4)
        win.close()
    finally:
        release.set()


def test_plain_open_builds_complete_data_on_worker_and_keeps_gui_live(workspace, qtbot, monkeypatch):
    from minflux_viewer.plugins.msr_reader import workspace as module
    dialog, state = workspace
    entered, release = threading.Event(), threading.Event()
    original = module.build_datasets
    threads = []
    def slow(*args, **kwargs):
        threads.append(threading.get_ident())
        entered.set()
        assert release.wait(5)
        return original(*args, **kwargs)
    monkeypatch.setattr(module, "build_datasets", slow)
    heartbeat = []
    timer = QTimer(dialog)
    timer.timeout.connect(lambda: heartbeat.append(True))
    timer.start(5)
    try:
        dialog.preview_rows_spin.setValue(1)
        dialog._on_open_in_viewer()
        qtbot.waitUntil(entered.is_set)
        qtbot.waitUntil(lambda: len(heartbeat) >= 2)
        assert state.datasets == [] and threads[0] != threading.get_ident()
        release.set()
        qtbot.waitUntil(lambda: dialog._viewer_open_task is None, timeout=10000)
        assert len(state.datasets) == 1
        assert len(state.datasets[0].mfx_raw["tim"]) == 80
    finally:
        release.set()
        timer.stop()
