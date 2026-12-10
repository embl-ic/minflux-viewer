"""Reader bead-tool Undo, reopen choices and advanced-Open mapping failures.

- Undo last correction restores the working coordinates of the last Apply. A
  later change of the alignment reference or of the checked datasets changes
  no coordinates, so it must not make the Undo unavailable.
- A corrected Reader working copy reaches the viewer only through an explicit
  Update existing choice, and Undo followed by Update existing restores the
  uncorrected coordinates there. An unchanged repeat open reuses the loaded
  dataset without asking, whichever Open route loaded it first.
- In advanced Open, a confocal-mapping failure for one dataset is reported for
  that dataset; the other datasets of the same open are still installed.
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication, QMessageBox

from minflux_viewer.msr.acquisition import build_datasets
from minflux_viewer.msr.entry_identity import dataset_items
from tests import test_msr_mbm_workspace as mbm
from tests import test_msr_workspace as fixtures

acquisition_file = fixtures.acquisition_file
workspace = fixtures.workspace
two_sources = mbm.two_sources


def _wait(dialog, qtbot):
    qtbot.waitUntil(lambda: dialog._preview_task is None and dialog._viewer_open_task is None, timeout=60000)


def _choose(monkeypatch, seen, label):
    def exec_(box):
        seen.append(box.text())
        button = next(b for b in box.buttons() if b.text().replace("&", "") == label)
        monkeypatch.setattr(box, "clickedButton", lambda: button)
    monkeypatch.setattr(QMessageBox, "exec", exec_)


def _no_prompt(monkeypatch):
    monkeypatch.setattr(QMessageBox, "exec", lambda box: pytest.fail("unexpected prompt: " + box.text()))


@pytest.mark.parametrize("change", ["reference", "dataset toggled off and on"])
def test_undo_survives_an_alignment_choice_change(workspace, qtbot, monkeypatch, change):
    dialog, _state = workspace
    first = dialog.parsed["datasets"][0]
    second = copy.deepcopy(first)
    second.update(obf_stack_index=99, did="moving-did", display_name="moving")
    second["_mbm"]["xyz"] += np.array([3e-8, -4e-8, 2e-8])
    dialog.parsed["datasets"].append(second)
    window = mbm.open_tool(dialog, qtbot)
    window.datasets.item(1).setCheckState(Qt.CheckState.Checked)
    window.refresh()
    _wait(dialog, qtbot)
    entry = dataset_items(dialog.parsed)[0][1]
    before = entry["_mfx"]["loc"].copy()
    window.preview_drift()
    _wait(dialog, qtbot)
    window.apply_drift()
    assert not np.array_equal(before, entry["_mfx"]["loc"])
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[-1]))
    monkeypatch.setattr(QApplication, "beep", lambda: None)
    if change == "reference":
        window.reference.setCurrentIndex(1)
    else:
        window.datasets.item(1).setCheckState(Qt.CheckState.Unchecked)
        window.datasets.item(1).setCheckState(Qt.CheckState.Checked)
    window.refresh()
    _wait(dialog, qtbot)
    window.undo()
    assert warnings == []
    np.testing.assert_array_equal(entry["_mfx"]["loc"], before)


def test_correction_reaches_the_viewer_only_through_update_and_undo_restores_it(workspace, qtbot, monkeypatch):
    dialog, state = workspace
    _no_prompt(monkeypatch)
    dialog._on_open_in_viewer()
    _wait(dialog, qtbot)
    assert len(state.datasets) == 1
    loaded = state.datasets[0]
    x_before = np.array(loaded.attr["loc_x"], copy=True)
    dialog._on_open_in_viewer()
    _wait(dialog, qtbot)
    assert len(state.datasets) == 1 and state.datasets[0] is loaded
    window = mbm.open_tool(dialog, qtbot)
    for gri in window._beads._gri_checked:
        window._beads._on_toggle(gri, gri == 12)
    window.preview_drift()
    _wait(dialog, qtbot)
    window.apply_drift()
    seen = []
    _choose(monkeypatch, seen, "Update existing")
    dialog._on_open_in_viewer()
    _wait(dialog, qtbot)
    assert len(seen) == 1 and len(state.datasets) == 1
    corrected = state.datasets[0]
    assert corrected is not loaded
    assert corrected.metadata["msr_drift_correction"]["gris"] == [12]
    assert not np.array_equal(np.asarray(corrected.attr["loc_x"]), x_before)
    window.undo()
    dialog._on_open_in_viewer()
    _wait(dialog, qtbot)
    assert len(seen) == 2 and len(state.datasets) == 1
    np.testing.assert_array_equal(np.asarray(state.datasets[0].attr["loc_x"]), x_before)
    assert "msr_drift_correction" not in state.datasets[0].metadata
    window.close()


@pytest.mark.parametrize("first_route", ["_on_open_in_viewer", "_open_with_alignment"])
def test_unchanged_repeat_open_reuses_the_loaded_dataset_across_routes(workspace, qtbot, monkeypatch, first_route):
    dialog, state = workspace
    dialog._keep_open_after_import = True
    _no_prompt(monkeypatch)
    getattr(dialog, first_route)()
    _wait(dialog, qtbot)
    assert len(state.datasets) == 1
    loaded = state.datasets[0]
    for route in ("_on_open_in_viewer", "_open_with_alignment"):
        getattr(dialog, route)()
        _wait(dialog, qtbot)
        assert len(state.datasets) == 1 and state.datasets[0] is loaded


@pytest.mark.parametrize("error_type", [ValueError, KeyError, RuntimeError, OSError])
def test_one_failed_confocal_mapping_skips_only_that_dataset(workspace, monkeypatch, error_type):
    dialog, state = workspace
    first = build_datasets(dialog.parsed, dialog._current_path, prefs=state.prefs)[0]
    second = build_datasets(dialog.parsed, dialog._current_path, prefs=state.prefs)[0]
    second.file.name += " (second)"

    def mapping(dataset, *_args, **_kwargs):
        if dataset is second:
            raise error_type("no image under this ROI")
        return []

    monkeypatch.setattr("minflux_viewer.ui.analysis.confocal_mapping_dialog.apply_confocal_mapping_options", mapping)
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[-1]))
    options = type("Options", (), {"choices": [object()]})()
    key = dataset_items(dialog.parsed)[0][0]
    dialog._keep_open_after_import = True
    dialog._viewer_open_context = dict(msr_path=Path(dialog._current_path), individual=True, viewer_transforms={},
                                       align_choice=None, confocal_options=options, n_jobs=2, last_pct=-1)
    dialog._on_viewer_open_built([dict(key=key, dataset=first, logs=[], error=None),
                                  dict(key=key, dataset=second, logs=[], error=None)])
    assert any(dataset is first for dataset in state.datasets)
    assert not any(dataset is second for dataset in state.datasets)
    assert len(warnings) == 1 and "no image under this ROI" in warnings[0]


def _apply(dialog, qtbot, *, two_channels=False):
    if two_channels:
        second = copy.deepcopy(dialog.parsed["datasets"][0])
        second.update(obf_stack_index=99, did="moving-did", display_name="moving")
        second["_mbm"]["xyz"] += np.array([3e-8, -4e-8, 2e-8])
        dialog.parsed["datasets"].append(second)
    window = mbm.open_tool(dialog, qtbot)
    if two_channels:
        window.datasets.item(1).setCheckState(Qt.CheckState.Checked)
        window.refresh()
        _wait(dialog, qtbot)
    originals = [entry["_mfx"]["loc"].copy() for _key, entry in dataset_items(dialog.parsed)]
    window.preview_drift()
    _wait(dialog, qtbot)
    window.apply_drift()
    assert window._undo is not None
    return window, originals


def test_undo_after_alignment_fit_restores_all_applied_targets(workspace, qtbot):
    dialog, _state = workspace
    window, originals = _apply(dialog, qtbot, two_channels=True)
    window.reference.setCurrentIndex(1)
    window.refresh()
    _wait(dialog, qtbot)
    window.align()
    _wait(dialog, qtbot)
    assert window._alignment is not None
    window.undo()
    assert window._undo is None and window._alignment is None
    for (_key, entry), expected in zip(dataset_items(dialog.parsed), originals):
        np.testing.assert_array_equal(entry["_mfx"]["loc"], expected)
        assert "drift_correction" not in entry


def test_undo_when_no_datasets_checked_and_later_refresh(workspace, qtbot):
    dialog, _state = workspace
    window, originals = _apply(dialog, qtbot)
    window.datasets.item(0).setCheckState(Qt.CheckState.Unchecked)
    window.undo()
    assert window._undo is None and not window._matches(window._prepared_capture)
    np.testing.assert_array_equal(dialog.parsed["datasets"][0]["_mfx"]["loc"], originals[0])
    window.datasets.item(0).setCheckState(Qt.CheckState.Checked)
    window.refresh()
    _wait(dialog, qtbot)
    assert window._selection()


@pytest.mark.parametrize("change", ["coordinates", "recipe", "array identity", "parsed identity", "disk revision", "running task"])
def test_undo_refuses_newer_work_without_partial_restore(workspace, qtbot, monkeypatch, change):
    dialog, _state = workspace
    window, _originals = _apply(dialog, qtbot, two_channels=True)
    entry = dataset_items(dialog.parsed)[1][1]
    if change == "coordinates":
        entry["_mfx"]["loc"][0, 0] += 1e-8
    elif change == "recipe":
        entry["drift_correction"]["smooth_samples"] += 1
    elif change == "array identity":
        entry["_mfx"] = entry["_mfx"].copy()
    elif change == "parsed identity":
        dialog._parsed_sources[window.path] = dict(dialog.parsed)
    elif change == "disk revision":
        with Path(window.path).open("ab") as stream:
            stream.write(b"external change")
    else:
        dialog._viewer_open_task = object()
    before = [(item["_mfx"]["loc"].copy(), copy.deepcopy(item["drift_correction"]))
              for _key, item in dataset_items(dialog.parsed)]
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[-1]))
    monkeypatch.setattr(QApplication, "beep", lambda: None)
    try:
        window.undo()
        assert len(warnings) == 1 and "Undo Reader drift correction" in warnings[0]
        assert window._undo is not None
        for (_key, item), (coordinates, recipe) in zip(dataset_items(dialog.parsed), before):
            np.testing.assert_array_equal(item["_mfx"]["loc"], coordinates)
            assert item["drift_correction"] == recipe
    finally:
        if change == "running task":
            dialog._viewer_open_task = None


def test_reopening_tool_with_a_different_selection_preserves_undo(workspace, qtbot):
    dialog, _state = workspace
    window, originals = _apply(dialog, qtbot, two_channels=True)
    # Add a second view to include the synthetic channel, then select just it.
    root = dialog._build_tree_from_result(dialog.parsed)
    dialog.tree.setCurrentItem(root.child(1))
    assert dialog._view_mbm() is window
    _wait(dialog, qtbot)
    assert window._undo is not None and len(window._keys()) == 1
    window.undo()
    for (_key, entry), expected in zip(dataset_items(dialog.parsed), originals):
        np.testing.assert_array_equal(entry["_mfx"]["loc"], expected)


def test_source_switch_requires_choice_before_discarding_undo(two_sources, qtbot, monkeypatch):
    dialog, _state, _first, _entry, second, _other = two_sources
    window, _originals = _apply(dialog, qtbot)
    previous_path = window.path
    previous_undo = window._undo
    other_index = 1 - window.sources.currentIndex()
    questions = []

    def cancel(*args):
        questions.append(args[2])
        return QMessageBox.StandardButton.Cancel

    monkeypatch.setattr(QMessageBox, "question", cancel)
    window.sources.setCurrentIndex(other_index)
    assert window.path == previous_path and window._undo is previous_undo
    assert "Applied corrections stay" in questions[0]
    monkeypatch.setattr(QMessageBox, "question", lambda *_args: QMessageBox.StandardButton.Yes)
    window.sources.setCurrentIndex(other_index)
    _wait(dialog, qtbot)
    assert window.path != previous_path and window._undo is None
    assert any(entry.get("drift_correction") for _key, entry in dataset_items(dialog._parsed_sources[previous_path]))
    # A multi-file selection announces that the tool still operates on one source.
    dialog.tree.clearSelection()
    dialog.tree.topLevelItem(0).setSelected(True)
    second.setSelected(True)
    dialog._view_mbm()
    _wait(dialog, qtbot)
    assert not dialog._mbm_workspace.selection_scope.isHidden()


def test_selecting_another_parsed_file_keeps_source_scoped_undo(two_sources, qtbot, monkeypatch):
    dialog, _state, first, _entry, _second, _other = two_sources
    window, _originals = _apply(dialog, qtbot)
    previous_path, previous_undo = window.path, window._undo
    dialog.tree.setCurrentItem(first)
    assert dialog._current_path != previous_path
    assert dialog._mbm_workspace is window and window._undo is previous_undo
    monkeypatch.setattr(QMessageBox, "question", lambda *_args: QMessageBox.StandardButton.Cancel)
    assert dialog._view_mbm() is window
    assert window.path == previous_path and window._undo is previous_undo
    window.undo()
    assert window._undo is None


@pytest.mark.parametrize("cancel_mapping", [True, False])
def test_mapping_failure_does_not_replace_loaded_failed_target(workspace, monkeypatch, cancel_mapping):
    dialog, state = workspace
    loaded = build_datasets(dialog.parsed, dialog._current_path, prefs=state.prefs)[0]
    state.add_dataset(loaded)
    failed = build_datasets(dialog.parsed, dialog._current_path, prefs=state.prefs)[0]
    failed.metadata["msr_drift_correction"] = {"gris": [12]}
    good = build_datasets(dialog.parsed, dialog._current_path, prefs=state.prefs)[0]
    good.file.name += " (good channel)"

    def mapping(dataset, *_args, **_kwargs):
        if dataset is failed:
            raise ValueError("Manual confocal alignment was cancelled" if cancel_mapping else "broken ROI")
        return []

    monkeypatch.setattr("minflux_viewer.ui.analysis.confocal_mapping_dialog.apply_confocal_mapping_options", mapping)
    monkeypatch.setattr(QMessageBox, "warning", lambda *_args: None)
    _no_prompt(monkeypatch)
    options = type("Options", (), {"choices": [object()]})()
    key = dataset_items(dialog.parsed)[0][0]
    dialog._keep_open_after_import = True
    dialog._viewer_open_context = dict(msr_path=Path(dialog._current_path), individual=True, viewer_transforms={},
                                       align_choice=None, confocal_options=options, n_jobs=2, last_pct=-1)
    dialog._on_viewer_open_built([dict(key=key, dataset=good, logs=[], error=None),
                                  dict(key=key, dataset=failed, logs=[], error=None)])
    assert state.datasets[0] is loaded and all(dataset is not failed for dataset in state.datasets)
    assert len(state.datasets) == (1 if cancel_mapping else 2)
    if not cancel_mapping:
        assert state.datasets[1] is good


@pytest.mark.parametrize("route", ["_on_open_in_viewer", "_open_with_alignment"])
def test_cancel_reopen_finishes_log_and_status_progress(workspace, qtbot, monkeypatch, route):
    dialog, state = workspace
    loaded = build_datasets(dialog.parsed, dialog._current_path, prefs=state.prefs)[0]
    state.add_dataset(loaded)
    _apply(dialog, qtbot)
    seen = []
    _choose(monkeypatch, seen, "Cancel")
    messages, logs = [], []
    state.status_message.connect(messages.append)
    monkeypatch.setattr(state, "log_progress", lambda message, **kwargs: logs.append((message, kwargs)))
    getattr(dialog, route)()
    _wait(dialog, qtbot)
    assert len(seen) == 1 and state.datasets == [loaded]
    assert messages[-1].endswith("cancelled.")
    assert logs[-1][0].endswith("cancelled.") and logs[-1][1]["final"]
