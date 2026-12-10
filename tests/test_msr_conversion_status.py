"""Conversion progress stays readable, modeless and available after completion."""
from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from PyQt6.QtWidgets import QFileDialog, QPushButton, QStatusBar

from minflux_viewer.plugins.msr_reader.json_view_dialog import JsonViewDialog
from tests import test_msr_workspace as fixtures

acquisition_file = fixtures.acquisition_file
workspace = fixtures.workspace


def _job(dialog, tmp_path):
    dialog.out_dir_edit.setText(str(tmp_path / "outputs"))
    for name in ("zarr", "mat", "json", "csv"):
        getattr(dialog, "fmt_" + name).setChecked(False)
    dialog.fmt_npy.setChecked(True)
    return dialog._job()


def test_conversion_shows_percentage_main_status_and_retained_results(workspace, tmp_path, qtbot, monkeypatch):
    dialog, _state = workspace
    job = _job(dialog, tmp_path)
    monkeypatch.setattr(dialog, "_job", lambda: job)
    bar = QStatusBar()
    qtbot.addWidget(bar)
    dialog._owner = SimpleNamespace(statusBar=lambda: bar)
    dialog._convert()
    status = dialog._conversion_status
    assert status.isVisible() and status.parentWidget() is None
    assert status.progress.maximum() == 1000 and dialog._progress_bar.maximum() == 1000
    qtbot.waitUntil(lambda: dialog._conversion_task is None, timeout=30000)
    assert status.isVisible() and status.progress.value() == 1000
    assert status.files.rowCount() == 1 and status.files.item(0, 1).text() == "completed"
    assert "1 completed" in status.summary.text() and "1 completed" in bar.currentMessage()
    assert "%" in status.log.toPlainText() and "Writing" in status.log.toPlainText()
    assert not any(isinstance(child, JsonViewDialog) for child in dialog._child_dialogs)
    dialog._remove_all_roots()
    assert status.isVisible(), "Clearing parsed previews must keep a finished job report"
    output = tmp_path / "conversion.log"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_a: (str(output), ""))
    status.save_log()
    assert "completed:" in output.read_text(encoding="utf-8")
    assert "_viewer_metadata.json" in output.read_text(encoding="utf-8")
    opened = []
    monkeypatch.setattr("minflux_viewer.plugins.msr_reader.conversion_status.QDesktopServices.openUrl",
                        lambda url: opened.append(url.toLocalFile()) or True)
    next(button for button in status.findChildren(QPushButton) if button.text() == "Open output folder").click()
    assert [Path(path) for path in opened] == [tmp_path / "outputs"]


@pytest.mark.parametrize("close_reader", [False, True])
def test_stop_or_reader_close_discards_late_delivery(workspace, tmp_path, qtbot, monkeypatch, close_reader):
    dialog, _state = workspace
    job = _job(dialog, tmp_path)
    gate = threading.Event()
    entered = threading.Event()

    def convert(*, progress, check_cancelled):
        progress(0.25, 1, "Writing a table")
        entered.set()
        gate.wait(10)
        check_cancelled()
        pytest.fail("Cancellation checkpoint should stop this job")

    monkeypatch.setattr(job, "convert", convert)
    monkeypatch.setattr(dialog, "_job", lambda: job)
    dialog._convert()
    status = dialog._conversion_status
    qtbot.waitUntil(lambda: entered.is_set() and status.progress.value() == 250, timeout=10000)
    try:
        if close_reader:
            assert dialog.close()
        else:
            status.stop_button.click()
            assert not status.stop_button.isEnabled() and "Stopping" in status.stage.text()
    finally:
        gate.set()
    qtbot.waitUntil(lambda: dialog._conversion_task is None, timeout=10000)
    if not close_reader:
        assert status.isVisible() and status.progress.value() < 1000
        assert "Stopped" in status.summary.text() and status.close_button.isEnabled()


def test_conversion_failure_uses_the_compact_status_view(workspace, tmp_path, qtbot, monkeypatch):
    dialog, _state = workspace
    job = _job(dialog, tmp_path)
    def fail(**_kwargs):
        raise RuntimeError("Output failed")
    monkeypatch.setattr(job, "convert", fail)
    monkeypatch.setattr(dialog, "_job", lambda: job)
    dialog._convert()
    qtbot.waitUntil(lambda: dialog._conversion_task is None, timeout=10000)
    status = dialog._conversion_status
    assert "Output failed" in status.stage.text()
    assert status.close_button.isEnabled() and status.progress.value() < 1000


def test_long_file_names_do_not_widen_the_progress_window(qtbot):
    from minflux_viewer.plugins.msr_reader.conversion_status import ConversionStatusDialog

    status = ConversionStatusDialog("D:/output", 1)
    qtbot.addWidget(status)
    status.show()
    before = status.minimumSizeHint().width()
    status.update_progress(0.1, 1, "Writing " + "very_long_filename_" * 100 + ".csv")
    assert status.minimumSizeHint().width() <= before + 1
    status.finish(dict(files=[], completed=1, failed=0, stopped=0, pending=0))
