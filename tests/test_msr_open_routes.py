"""How an MSR opens: the agreed routing, grouping and source-return rules.

- A vendor file opens in the Reader unless Preferences choose Direct.
- Direct opens complete datasets at recorded coordinates, one overlay group per
  file, with the same overlay record the Reader writes (alignment: none).
- A file this application saved restores its saved state on every route.
- Dataset Manager > View in MSR Reader jumps to the dataset only when the
  source revision still matches.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("PyQt6")

from tests.test_msr_conversion_contract import write_acquisition  # noqa: E402
from tests.test_msr_entry_identity import _mfx  # noqa: E402


def _terminal_records(caplog, name):
    return [record.getMessage() for record in caplog.records
            if record.name == "minflux_viewer.file_open" and name in record.getMessage()
            and record.getMessage().startswith(("[open] OPENED", "[open] FAILED", "[open] SKIPPED"))]


@pytest.mark.parametrize("phase", ["build", "install"])
def test_direct_open_records_success_and_post_parse_failure(qtbot, tmp_path, monkeypatch, caplog, phase):
    from PyQt6.QtWidgets import QMessageBox

    from minflux_viewer.msr import quick_open

    caplog.set_level(logging.INFO, logger="minflux_viewer.file_open")
    source = write_acquisition(tmp_path / "direct.msr", "run")
    window = _window(qtbot, _state("direct"))
    errors = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *_args: errors.append(True))
    window._open_msr_dialog(str(source))
    qtbot.waitUntil(lambda: bool(_terminal_records(caplog, source.name)), timeout=30000)
    assert len(_terminal_records(caplog, source.name)) == 1
    assert _terminal_records(caplog, source.name)[0].startswith("[open] OPENED")
    caplog.clear()

    def failed_build(*_args, **_kwargs):
        raise ValueError("dataset assembly failed")

    if phase == "build":
        monkeypatch.setattr(quick_open, "datasets_from_parsed", failed_build)
    else:
        from minflux_viewer.ui.common import msr_install
        monkeypatch.setattr(msr_install, "install_datasets", failed_build)
    window._open_msr_dialog(str(source))
    qtbot.waitUntil(lambda: bool(errors), timeout=30000)
    assert len(_terminal_records(caplog, source.name)) == 1
    assert _terminal_records(caplog, source.name)[0].startswith("[open] FAILED")
    assert not getattr(window, "_plugin_msr_reader_dialogs", None)
    window.close()


@pytest.mark.parametrize("fail", [False, True])
def test_metadata_viewer_records_one_terminal_result(qtbot, tmp_path, monkeypatch, caplog, fail):
    from PyQt6.QtWidgets import QDialog, QMessageBox

    from minflux_viewer.core.msr_export_metadata import payload
    from minflux_viewer.ui.common import modeless

    caplog.set_level(logging.INFO, logger="minflux_viewer.file_open")
    source = tmp_path / "metadata.json"
    source.write_text(json.dumps(payload("file_metadata", {})), encoding="utf-8")
    window = _window(qtbot, _state())
    monkeypatch.setattr(QMessageBox, "critical", lambda *_args: None)
    if fail:
        def fail_show(*_args, **_kwargs):
            raise RuntimeError("could not display metadata")
        monkeypatch.setattr(modeless, "show_modeless", fail_show)
    window._route_file(str(source))
    records = _terminal_records(caplog, source.name)
    assert len(records) == 1
    assert records[0].startswith("[open] FAILED" if fail else "[open] OPENED")
    for child in list(window.findChildren(QDialog)):
        child.close()
    window.close()


def test_reader_stop_delivers_partial_conversion_results(qtbot, tmp_path, monkeypatch):
    from minflux_viewer.msr.msr_parser import parse_general
    from minflux_viewer.plugins.msr_reader import workspace

    first = write_acquisition(tmp_path / "first.msr", "run")
    second = write_acquisition(tmp_path / "second.msr", "run")
    parsed = parse_general(str(first), str(tmp_path), log=lambda _line: None)
    reader = workspace.MsrWorkspaceDialog(msr_path=str(first), parsed=parsed)
    qtbot.addWidget(reader)
    reader.add_paths([second])
    reader.export_scope.setCurrentIndex(2)
    reader.out_dir_edit.setText(str(tmp_path / "out"))
    for name in ("mat", "json", "csv", "zarr"):
        getattr(reader, "fmt_" + name).setChecked(False)
    reader.fmt_npy.setChecked(True)
    queued = []
    monkeypatch.setattr(workspace, "shared_thread_pool", lambda _name: SimpleNamespace(start=queued.append))
    results = []
    real_done = reader._conversion_done

    def done(result):
        results.append(result)
        real_done(result)

    monkeypatch.setattr(reader, "_conversion_done", done)
    reader._convert()
    task = queued[0]
    task.signals.stage.connect(lambda label: task.cancel() if "Reading second.msr" in label else None)
    task.run()
    assert len(results) == 1
    assert [item["status"] for item in results[0]["files"]] == ["completed", "stopped"]
    assert "1 stopped" in reader._status.text()
    status = reader._conversion_status
    assert status.isVisible() and status.close_button.isEnabled()
    assert status.files.rowCount() == 2
    assert [status.files.item(row, 1).text() for row in range(2)] == ["completed", "stopped"]
    assert "1 stopped" in status.summary.text()
    assert status.progress.value() < status.progress.maximum()
    reader.close()


def _state(mode: str | None = None):
    from minflux_viewer.core.app_state import AppState

    state = AppState()
    state.save_prefs = lambda: None
    state.prefs["data"].update(compute_local_density=False, compute_loc_prec=False,
                               show_render=False, show_data_info=False,
                               show_dataset_manager=False)
    if mode is not None:
        state.prefs["file"]["msr_open_mode"] = mode
    return state


def _logged(state) -> list[str]:
    lines: list[str] = []
    real = state.log

    def log(message, *args, **kwargs):
        lines.append(str(message))
        try:
            return real(message, *args, **kwargs)
        except TypeError:
            return real(message)

    state.log = log
    return lines


def _window(qtbot, state):
    from minflux_viewer.ui.main_window import MainWindow

    window = MainWindow(state)
    qtbot.addWidget(window)
    return window


def _close_readers(window):
    for reader in list(getattr(window, "_plugin_msr_reader_dialogs", None) or ()):
        reader.close()


def test_a_vendor_file_opens_in_the_reader_by_default(qtbot, tmp_path):
    source = write_acquisition(tmp_path / "x.msr", "red")
    state = _state()
    assert state.prefs["file"]["msr_open_mode"] == "reader"
    window = _window(qtbot, state)
    window._open_msr_dialog(str(source))
    qtbot.waitUntil(lambda: bool(getattr(window, "_plugin_msr_reader_dialogs", None)),
                    timeout=30000)
    assert state.datasets == []
    _close_readers(window)
    window.close()


def test_direct_opening_groups_a_files_datasets_without_alignment(qtbot, tmp_path):
    source = write_acquisition(tmp_path / "x.msr", "red", "green")
    state = _state("direct")
    window = _window(qtbot, state)
    window._open_msr_dialog(str(source))
    qtbot.waitUntil(lambda: len(state.datasets) == 2, timeout=30000)
    assert [ds.name for ds in state.datasets] == ["x.msr | red", "x.msr | green"]
    groups = {ds.state.get("overlay_id") for ds in state.datasets}
    assert len(groups) == 1 and None not in groups
    for ds in state.datasets:
        assert ds.metadata["overlay_alignment_mode"] == "none"
        assert ds.metadata["overlay_reference"] == "red"
        assert "overlay_transform" not in ds.state             # recorded coordinates
    assert not getattr(window, "_plugin_msr_reader_dialogs", None)
    window.close()


def test_direct_opening_keeps_same_label_datasets_apart(qtbot, tmp_path):
    source = write_acquisition(tmp_path / "x.msr", "run", "run")
    state = _state("direct")
    window = _window(qtbot, state)
    window._open_msr_dialog(str(source))
    qtbot.waitUntil(lambda: len(state.datasets) == 2, timeout=30000)
    assert len({ds.name for ds in state.datasets}) == 2
    assert sorted(ds.metadata["msr_dataset_stack_index"] for ds in state.datasets) == [0, 1]
    window.close()


@pytest.mark.parametrize("mode", ["reader", "direct"])
def test_a_saved_viewer_msr_restores_its_state_on_every_route(qtbot, tmp_path, mode):
    from minflux_viewer.core import loader
    from minflux_viewer.msr.writer import write_datasets_msr

    saved = loader.load_from_mfx_array(_mfx(60, seed=4), name="saved")
    source = write_datasets_msr(tmp_path / "saved.msr", [saved])
    state = _state(mode)
    lines = _logged(state)
    window = _window(qtbot, state)
    window._open_msr_dialog(str(source))
    qtbot.waitUntil(lambda: len(state.datasets) == 1, timeout=30000)
    assert any("restoring its saved processing state" in line for line in lines)
    assert not getattr(window, "_plugin_msr_reader_dialogs", None)
    window.close()


def _view_in_reader(monkeypatch, metadata):
    from minflux_viewer.ui.tools.dataset_manager import DatasetManager

    calls, warnings = [], []
    monkeypatch.setattr("minflux_viewer.ui.dialogs.msr_import_dialog.open_msr",
                        lambda path, state, owner, focus_key=None: calls.append((path, focus_key)))
    manager = SimpleNamespace(
        _state=SimpleNamespace(datasets=[SimpleNamespace(metadata=metadata)],
                               log=lambda message, *args, **kwargs: warnings.append(message)),
        _owner=None)
    DatasetManager._view_in_msr_reader(manager, 0)
    return calls, warnings


def test_view_in_reader_jumps_to_the_dataset_of_an_unchanged_source(monkeypatch, tmp_path):
    source = write_acquisition(tmp_path / "x.msr", "red")
    stat = source.stat()
    calls, warnings = _view_in_reader(monkeypatch, {
        "msr_source_path": str(source), "msr_dataset_key": "obf:0",
        "msr_source_size": stat.st_size, "msr_source_mtime_ns": stat.st_mtime_ns})
    assert calls == [(str(source), "obf:0")] and warnings == []


def test_view_in_reader_does_not_jump_into_a_changed_source(monkeypatch, tmp_path):
    source = write_acquisition(tmp_path / "x.msr", "red")
    stat = source.stat()
    calls, warnings = _view_in_reader(monkeypatch, {
        "msr_source_path": str(source), "msr_dataset_key": "obf:0",
        "msr_source_size": stat.st_size, "msr_source_mtime_ns": stat.st_mtime_ns - 1})
    assert calls == [(str(source), None)]
    assert warnings and "unverified" in warnings[0]


def test_the_reader_selects_the_dataset_it_was_opened_for(qtbot, tmp_path):
    from minflux_viewer.msr.entry_identity import dataset_items, entry_title
    from minflux_viewer.msr.msr_parser import parse_general
    from minflux_viewer.plugins.msr_reader.workspace import MsrWorkspaceDialog

    source = write_acquisition(tmp_path / "x.msr", "red", "green")
    parsed = parse_general(str(source), str(tmp_path), log=lambda _line: None)
    key, entry = dataset_items(parsed)[1]
    dialog = MsrWorkspaceDialog(_state(), str(source), parsed=parsed, focus_key=key)
    qtbot.addWidget(dialog)
    assert dialog.tree.currentItem().text(0) == entry_title(parsed, key, entry)
    assert dialog.open_target.currentData() is None          # inspecting is not opening
    dialog.close()


def test_copy_python_reproduces_an_export_with_a_working_correction(qtbot, tmp_path, monkeypatch):
    """The copied script re-reads the source and replays the correction recipe,
    so it writes the coordinates the Reader showed, not the file's originals."""
    import numpy as np
    from PyQt6.QtWidgets import QApplication, QMessageBox

    from minflux_viewer.msr.entry_identity import dataset_items
    from minflux_viewer.msr.mbm_drift import apply_correction
    from minflux_viewer.msr.msr_parser import parse_general
    from minflux_viewer.plugins.msr_reader.workspace import MsrWorkspaceDialog

    # Closing with a working correction asks first; never block a failed run.
    monkeypatch.setattr(QMessageBox, "question",
                        lambda *_args, **_kwargs: QMessageBox.StandardButton.Discard)
    source = write_acquisition(tmp_path / "in" / "x.msr", "red")
    parsed = parse_general(str(source), str(tmp_path), log=lambda _line: None)
    dialog = MsrWorkspaceDialog(_state(), str(source), parsed=parsed)
    qtbot.addWidget(dialog)
    _key, entry = dataset_items(dialog.parsed)[0]
    original = np.array(entry["_mfx"]["loc"])
    recipe = apply_correction(entry["_mfx"], entry["_mbm"], [12], reference="centroid")
    entry["drift_correction"] = {name: recipe[name] for name in
                                 ("gris", "smooth_samples", "reference", "reference_offset")}
    corrected = np.array(entry["_mfx"]["loc"])
    assert np.nanmax(np.abs(corrected - original)) > 1e-9          # metres: > 1 nm
    out = tmp_path / "out"
    dialog.out_dir_edit.setText(str(out))
    for name in ("zarr", "mat", "json", "csv"):
        getattr(dialog, f"fmt_{name}").setChecked(False)
    dialog.fmt_npy.setChecked(True)
    dialog._copy_python()
    script = QApplication.clipboard().text()
    dialog._source_state.clear()                  # the script must stand alone
    entry.pop("drift_correction", None)
    dialog.close()

    namespace: dict = {}
    exec(compile(script, "copied.py", "exec"), namespace)
    assert namespace["report"]["completed"] == 1
    (written,) = out.rglob("*_mfx.npy")
    np.testing.assert_allclose(np.load(written)["loc"], corrected, rtol=0, atol=1e-15)


def test_a_mixed_drop_adds_every_msr_it_contains(qtbot, tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QMessageBox

    from minflux_viewer.plugins.msr_reader.workspace import MsrWorkspaceDialog

    monkeypatch.setattr(QMessageBox, "critical", lambda *_args, **_kwargs: None)
    first = write_acquisition(tmp_path / "a.msr", "red")
    second = write_acquisition(tmp_path / "b.msr", "red")
    notes = tmp_path / "notes.txt"
    notes.write_text("not an acquisition", encoding="utf-8")
    dialog = MsrWorkspaceDialog(None)
    qtbot.addWidget(dialog)
    dialog.add_paths([str(first), str(notes), str(second)])
    qtbot.waitUntil(lambda: dialog._worker is None, timeout=30000)
    assert set(dialog._sources) == {str(Path(first)), str(Path(second))}
    dialog.close()
