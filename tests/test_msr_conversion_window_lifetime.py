"""The conversion window's lifetime cannot break the Reader or lose a result.

Two ordinary actions reach a deleted window:

- Escape on a QDialog calls ``reject()``. Since Qt 6.3 that closes the dialog
  without delivering a ``closeEvent``, so the window's "cannot close while the
  job runs" guard is skipped, and ``WA_DeleteOnClose`` deletes it. Later
  progress and the result are then delivered to a deleted window.
- Parsed content > Remove all walks the Reader's modeless windows. A finished
  conversion window (or an MBM info window) the user already closed is
  deleted but still listed there.
"""
from __future__ import annotations

import threading

import pytest
from PyQt6 import sip
from PyQt6.QtCore import Qt

from tests import test_msr_workspace as fixtures

acquisition_file = fixtures.acquisition_file
workspace = fixtures.workspace


def _job(dialog, tmp_path):
    dialog.out_dir_edit.setText(str(tmp_path / "outputs"))
    for name in ("zarr", "mat", "json", "csv"):
        getattr(dialog, "fmt_" + name).setChecked(False)
    dialog.fmt_npy.setChecked(True)
    return dialog._job()


def test_escape_cannot_discard_a_running_conversion_window(workspace, tmp_path, qtbot, monkeypatch):
    dialog, _state = workspace
    job = _job(dialog, tmp_path)
    gate, entered = threading.Event(), threading.Event()

    def convert(*, progress, check_cancelled):
        progress(0.25, 1, "Writing a table")
        entered.set()
        gate.wait(10)
        check_cancelled()
        progress(0.75, 1, "Writing another table")
        return dict(files=[], skipped=[], completed=1, failed=0, stopped=0, pending=0)

    monkeypatch.setattr(job, "convert", convert)
    monkeypatch.setattr(dialog, "_job", lambda: job)
    dialog._convert()
    status = dialog._conversion_status
    qtbot.waitUntil(lambda: entered.is_set() and status.progress.value() == 250, timeout=10000)
    # The worker always finishes inside this block, and slot exceptions are
    # collected here, so nothing is delivered into the fixture's teardown.
    with qtbot.capture_exceptions() as raised:
        try:
            qtbot.keyClick(status, Qt.Key.Key_Escape)
            qtbot.wait(50)                   # let a deferred delete happen
        finally:
            gate.set()
        qtbot.waitUntil(lambda: dialog._conversion_task is None, timeout=10000)
    assert not sip.isdeleted(status), "Escape deleted the window of a running job"
    assert not raised, [str(exc) for _type, exc, _tb in raised]
    assert status.isVisible()
    assert "1 completed" in status.summary.text()


@pytest.mark.parametrize("close_action", ["button", "escape"])
def test_remove_all_after_closing_the_finished_conversion_window(workspace, tmp_path, qtbot, monkeypatch, close_action):
    dialog, _state = workspace
    job = _job(dialog, tmp_path)
    monkeypatch.setattr(dialog, "_job", lambda: job)
    dialog._convert()
    qtbot.waitUntil(lambda: dialog._conversion_task is None, timeout=30000)
    status = dialog._conversion_status
    assert "1 completed" in status.summary.text()
    if close_action == "button":
        status.close_button.click()
    else:
        qtbot.keyClick(status, Qt.Key.Key_Escape)
    qtbot.waitUntil(lambda: sip.isdeleted(status), timeout=5000)
    dialog._remove_all_roots()
    assert dialog.tree.topLevelItemCount() == 0


def test_deleted_status_window_cannot_break_stop_or_result_delivery(workspace, tmp_path, qtbot, monkeypatch):
    dialog, _state = workspace
    job = _job(dialog, tmp_path)
    gate, entered = threading.Event(), threading.Event()

    def convert(*, progress, check_cancelled):
        progress(0.25, 1, "Writing a table")
        entered.set()
        gate.wait(10)
        check_cancelled()

    monkeypatch.setattr(job, "convert", convert)
    monkeypatch.setattr(dialog, "_job", lambda: job)
    dialog._convert()
    status = dialog._conversion_status
    qtbot.waitUntil(lambda: entered.is_set() and status.progress.value() == 250, timeout=10000)
    with qtbot.capture_exceptions() as raised:
        try:
            sip.delete(status)
            dialog._conversion_progress(0.5, 1, "Another phase")
            dialog._stop_conversion()
        finally:
            gate.set()
        qtbot.waitUntil(lambda: dialog._conversion_task is None, timeout=10000)
    assert not raised
    assert dialog._conversion_status is None
    assert "pending" in dialog._status.text()
