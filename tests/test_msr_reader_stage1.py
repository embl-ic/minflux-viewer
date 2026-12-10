"""The MSR reader keeps each source entry's data, choices and corrections apart.

Qt-side companion of ``test_msr_entry_identity.py``: the reader's background
open, its selection resets, its drift-correction bookkeeping and the batch
task, driven with the same synthetic parses (a run and its companion under one
label and DID, addressed by OBF stack).
"""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PyQt6")

from tests.test_msr_entry_identity import (  # noqa: E402
    _entry,
    _mfx,
    _parsed,
    _run_and_companion,
    _series,
    obf_images,  # noqa: F401 - fixture
)


@pytest.fixture(scope="module")
def _app(qapp):
    return qapp


def _quiet_state():
    from minflux_viewer.core.app_state import AppState

    state = AppState()
    state.prefs.setdefault("data", {}).update(
        compute_local_density=False, compute_loc_prec=False)
    return state


def _open_all(dlg, monkeypatch, align_choice) -> list:
    """Run the reader's real background open over every dataset and wait for
    it to deliver. Returns every dataset the worker built, in build order."""
    from PyQt6.QtWidgets import QApplication

    monkeypatch.setattr(dlg, "_open_obf_series_group", lambda raws: False)
    monkeypatch.setattr(dlg, "_ask_viewer_channel_alignment", lambda plan: align_choice)
    built: list = []
    real_build = dlg._build_viewer_dataset

    def build(job, **kwargs):
        dataset = real_build(job, **kwargs)
        built.append(dataset)                  # list.append: safe from the worker
        return dataset

    monkeypatch.setattr(dlg, "_build_viewer_dataset", build)
    dlg._on_open_in_viewer()
    deadline = time.monotonic() + 30
    while dlg._viewer_open_task is not None and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(0.005)
    assert dlg._viewer_open_task is None, "the open did not finish"
    for _ in range(20):
        QApplication.processEvents()
    return built


# ---------------------------------------------------------------------------
# Opening
# ---------------------------------------------------------------------------


def test_reader_open_builds_each_same_label_entry_from_its_own_data(_app, monkeypatch):
    from minflux_viewer.plugins.msr_reader import msr_reader_dialog as mrd

    parsed, run, companion = _run_and_companion()
    dlg = mrd.MsrReaderDialog(state=_quiet_state())
    dlg._store_parse_result(parsed)
    built = _open_all(dlg, monkeypatch, mrd._OPEN_INDIVIDUAL)

    by_stack = {d.metadata["msr_dataset_stack_index"]: d for d in built}
    assert sorted(by_stack) == [3, 7]
    for stack, entry in ((3, run), (7, companion)):
        ds = by_stack[stack]
        assert np.array_equal(ds.mfx_raw["tim"], entry["_mfx"]["tim"])
        assert np.array_equal(np.unique(ds.metadata["mbm_points"]["gri"]),
                              np.unique(entry["_mbm"]["gri"]))
        assert ds.metadata["mbm_used"] == entry["_mbm_meta"]["used"]
        assert ds.metadata["msr_dataset_name"] == "run"


def test_both_same_label_entries_are_opened(_app, monkeypatch):
    from minflux_viewer.plugins.msr_reader import msr_reader_dialog as mrd

    state = _quiet_state()
    parsed, _run, _companion = _run_and_companion()
    dlg = mrd.MsrReaderDialog(state=state)
    dlg._store_parse_result(parsed)
    _open_all(dlg, monkeypatch, mrd._OPEN_INDIVIDUAL)
    assert sorted(d.metadata["msr_dataset_stack_index"] for d in state.datasets) == [3, 7]


def test_one_of_two_same_label_datasets_can_be_left_out(_app):
    from minflux_viewer.plugins.msr_reader.msr_reader_dialog import MsrReaderDialog

    parsed, _run, _companion = _run_and_companion()
    dlg = MsrReaderDialog(state=None)
    try:
        dlg._store_parse_result(parsed)
        listed = dlg._gather_datasets_for_dialog()
        assert [d["key"] for d in listed] == ["obf:3", "obf:7"]
        assert len({d["name"] for d in listed}) == 2       # told apart on screen
        dlg.field_selection = {"obf:7": {"checked": False, "mfx": None, "mbm": None}}
        assert dlg._viewer_import_plan() == {"obf:3": None}
    finally:
        dlg.close()


# ---------------------------------------------------------------------------
# Choices belong to one source
# ---------------------------------------------------------------------------


def test_choices_saved_by_an_older_version_are_not_applied_to_a_new_file(
        _app, tmp_path, monkeypatch):
    """An existing installation's settings hold a dataset choice by label and
    raw image indices from whatever file was open last."""
    from minflux_viewer.plugins.msr_reader.msr_reader_dialog import MsrReaderDialog

    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({
        "field_selection": {"run": {"checked": False, "mfx": ["loc"], "mbm": None}},
        "image_field_selection": [0, 3],
    }), encoding="utf-8")
    monkeypatch.setattr(MsrReaderDialog, "_settings_path", lambda self: settings)
    dlg = MsrReaderDialog(state=None)
    try:
        assert dlg.field_selection == {}
        assert dlg.image_field_selection == set()
        parsed, _run, _companion = _run_and_companion()
        dlg._store_parse_result(parsed)
        assert dlg._viewer_import_plan() == {"obf:3": None, "obf:7": None}
    finally:
        dlg.close()


def test_both_reset_paths_drop_the_previous_sources_choices(_app):
    from minflux_viewer.plugins.msr_reader.msr_reader_dialog import MsrReaderDialog

    first, _run, _companion = _run_and_companion()
    second = _parsed([_entry(1, "other", mfx=_mfx(30, seed=4))])
    dlg = MsrReaderDialog(state=None)
    try:
        def choose():
            dlg.field_selection = {"obf:3": {"checked": False, "mfx": None, "mbm": None}}
            dlg.image_field_selection = {0, 3}
            dlg._bead_unchecked_gris = {12}

        dlg._store_parse_result(first)
        choose()
        dlg._store_parse_result(dlg.parsed)        # the same source: kept
        assert dlg.image_field_selection == {0, 3}

        dlg._store_parse_result(second)            # another source
        assert dlg.field_selection == {}
        assert dlg.image_field_selection == set()
        assert not dlg._bead_unchecked_gris

        choose()
        dlg._reset_parse_state()                   # before a new parse
        assert dlg.field_selection == {}
        assert dlg.image_field_selection == set()
        assert not dlg._bead_unchecked_gris

        dlg.image_field_selection = None           # "all images" is a rule
        dlg._reset_parse_state()
        assert dlg.image_field_selection is None
    finally:
        dlg.close()


# ---------------------------------------------------------------------------
# Drift correction
# ---------------------------------------------------------------------------


def test_a_drift_correction_is_recorded_on_the_entry_it_changed(_app, monkeypatch):
    from PyQt6.QtWidgets import QDialog

    from minflux_viewer.msr.mbm_drift import apply_correction
    from minflux_viewer.plugins.msr_reader import drift_correction_dialog
    from minflux_viewer.plugins.msr_reader.msr_reader_dialog import MsrReaderDialog

    parsed, run, companion = _run_and_companion()
    run_loc = np.array(run["_mfx"]["loc"])
    companion_loc = np.array(companion["_mfx"]["loc"])

    class Dialog:
        """Applies the correction to the companion only, as a user would."""

        def __init__(self, entries, gris, parent=None):
            self.applied = []
            self._entries, self._gris = entries, gris

        def exec(self):
            (target,) = [e for e in self._entries if e["key"] == "obf:7"]
            assert target["mfx"] is companion["_mfx"]
            result = apply_correction(target["mfx"], target["points"], self._gris,
                                      reference="centroid")
            result.update(name=target["name"], key=target["key"])
            self.applied.append(result)
            return QDialog.DialogCode.Accepted

        def deleteLater(self):
            pass

    monkeypatch.setattr(drift_correction_dialog, "DriftCorrectionDialog", Dialog)
    dlg = MsrReaderDialog(state=None)
    try:
        dlg._store_parse_result(parsed)
        assert [e["key"] for e in dlg._drift_correction_entries()] == ["obf:3", "obf:7"]
        dlg._run_bead_drift_correction([21])
        recipe = companion["drift_correction"]
        assert recipe["gris"] == [21] and recipe["reference"] == "centroid"
        assert len(recipe["reference_offset"]) == 3
        assert "drift_correction" not in run
        assert np.array_equal(run["_mfx"]["loc"], run_loc)
        assert not np.array_equal(companion["_mfx"]["loc"], companion_loc)
    finally:
        dlg.close()


# ---------------------------------------------------------------------------
# Batch and Dataset Manager
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("obf_images")               # stack 11 cannot be read
def test_a_batch_records_an_image_failure_as_a_failed_file(_app, tmp_path, monkeypatch):
    from minflux_viewer.plugins.msr_reader.batch_export_task import _BatchExportTask

    parsed = _parsed([_entry(3, "run", mfx=_mfx(50, seed=1))],
                     image_series=[_series(11, "overview")])         # unreadable
    monkeypatch.setattr("minflux_viewer.msr.parse_msr_general",
                        lambda path, tmp, log=None: parsed)
    source = tmp_path / "a.msr"
    source.write_bytes(b"")
    task = _BatchExportTask([source], {source: tmp_path / "out" / "a"}, ["npy"],
                            str(tmp_path), mfx_sel=None, mbm_sel=None,
                            image_names=None, field_selection={}, image_indices=None)
    finished = []
    task.signals.finished.connect(lambda *args: finished.append(args))
    task.run()
    exported, failures, cancelled = finished[-1]
    assert exported == 0 and not cancelled
    assert len(failures) == 1
    assert failures[0][0] == source and "cannot read stack 11" in failures[0][1]


@pytest.mark.parametrize(("path", "expected"), [
    (r"D:\data\scan.obf", True), (r"D:\data\run.MSR", True),
    (r"D:\data\run.npy", False), ("", False)])
def test_dataset_sources_include_obf_files(path, expected):
    from minflux_viewer.ui.tools.dataset_manager import DatasetManager

    assert DatasetManager._has_msr_source(
        SimpleNamespace(metadata={"msr_source_path": path})) is expected


# ---------------------------------------------------------------------------
# Dataset names in viewer records and the bead default
# ---------------------------------------------------------------------------


def _open_red_and_green(monkeypatch, align_choice):
    from minflux_viewer.plugins.msr_reader import msr_reader_dialog as mrd

    state = _quiet_state()
    lines: list[str] = []
    real_log = state.log

    def log(message, *args, **kwargs):
        lines.append(str(message))
        try:
            return real_log(message, *args, **kwargs)
        except TypeError:
            return real_log(message)

    monkeypatch.setattr(state, "log", log)
    state.status_message.connect(lambda text: lines.append(str(text)))
    parsed = _parsed([_entry(2, "red", did="d-red", mfx=_mfx(60, seed=1)),
                      _entry(5, "green", did="d-green", mfx=_mfx(60, seed=2))])
    dlg = mrd.MsrReaderDialog(state=state)
    dlg._store_parse_result(parsed)
    _open_all(dlg, monkeypatch, align_choice)
    assert len(state.datasets) == 2
    return state, lines


def test_the_data_window_names_the_dataset_not_its_stack(_app, monkeypatch):
    from minflux_viewer.plugins.msr_reader import msr_reader_dialog as mrd
    from minflux_viewer.ui.tools.data_window import _display_name

    state, _lines = _open_red_and_green(monkeypatch, mrd._OPEN_INDIVIDUAL)
    assert sorted(_display_name(ds) for ds in state.datasets) == [
        "x.msr | green", "x.msr | red"]


def test_the_overlay_record_names_the_channels(_app, monkeypatch):
    state, lines = _open_red_and_green(monkeypatch, None)     # one group, no alignment
    record = next(line for line in lines if line.startswith("MSR overlay loaded from"))
    assert "[red, green]" in record and "reference channel 'red'" in record
    assert {ds.metadata["overlay_reference"] for ds in state.datasets} == {"red"}


def test_open_progress_and_log_lines_name_the_datasets(_app, monkeypatch):
    from minflux_viewer.plugins.msr_reader import msr_reader_dialog as mrd

    _state, lines = _open_red_and_green(monkeypatch, mrd._OPEN_INDIVIDUAL)
    assert lines and not [line for line in lines if "obf:" in line]


def test_a_new_source_returns_to_the_common_bead_default(_app):
    from minflux_viewer.plugins.msr_reader.msr_reader_dialog import MsrReaderDialog

    parsed, _run, _companion = _run_and_companion()
    dlg = MsrReaderDialog(state=None)
    try:
        assert dlg._bead_unchecked_gris is None
        dlg._bead_unchecked_gris = {12}
        dlg._store_parse_result(parsed)
        assert dlg._bead_unchecked_gris is None
    finally:
        dlg.close()
