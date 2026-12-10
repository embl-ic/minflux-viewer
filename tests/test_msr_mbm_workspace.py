"""Combined tools retain numerical results and explicitly publish source-scoped corrections."""
import copy

import numpy as np
from PyQt6.QtWidgets import QMessageBox

from minflux_viewer.msr.entry_identity import dataset_items
from minflux_viewer.msr.mbm_drift import apply_correction, prepare_correction
from minflux_viewer.plugins.msr_reader.mbm_work import prepare_alignment, prepare_drift
from tests import test_msr_root_selection as root_fixtures
from tests import test_msr_workspace as fixtures

acquisition_file = fixtures.acquisition_file
workspace = fixtures.workspace
two_sources = root_fixtures.two_sources


def open_tool(dialog, qtbot):
    window = dialog._view_mbm()
    qtbot.addWidget(window)
    qtbot.waitUntil(lambda: dialog._preview_task is None, timeout=30000)
    assert window._beads is not None
    return window


def test_detached_drift_proposal_is_identical_to_existing_apply(workspace):
    dialog, _state = workspace
    key, entry = dataset_items(dialog.parsed)[0]
    original = entry["_mfx"].copy()
    expected = original.copy()
    stats = apply_correction(expected, entry["_mbm"], [12])
    coordinates, proposal = prepare_correction(original, entry["_mbm"], [12])
    np.testing.assert_array_equal(coordinates, expected["loc"])
    np.testing.assert_array_equal(original, entry["_mfx"])
    assert proposal == stats
    prepared = prepare_drift([(key, entry)], [12], lambda _message: None)[0]
    np.testing.assert_array_equal(prepared["preview"]["coordinates"], coordinates)
    assert prepared["preview"]["stats"] == stats


def test_preview_cancel_apply_undo_and_recipe_preservation(workspace, qtbot):
    dialog, state = workspace
    key, entry = dataset_items(dialog.parsed)[0]
    before = entry["_mfx"].copy()
    window = open_tool(dialog, qtbot)
    for gri in window._beads._gri_checked:
        window._beads._on_toggle(gri, gri == 12)
    window.preview_drift()
    qtbot.waitUntil(lambda: dialog._preview_task is None, timeout=30000)
    assert window._preview is not None
    np.testing.assert_array_equal(before, entry["_mfx"])
    window.apply_drift()
    assert entry["drift_correction"]["gris"] == [12]
    np.testing.assert_array_equal(before["lnc"], entry["_mfx"]["lnc"])
    assert np.any(before["loc"] != entry["_mfx"]["loc"])
    assert state.datasets == []
    assert dialog._source_state[window.path]["corrections"][key]["gris"] == [12]
    window.undo()
    np.testing.assert_array_equal(entry["_mfx"], before)
    assert "drift_correction" not in entry
    window.preview_drift()
    qtbot.waitUntil(lambda: dialog._preview_task is None, timeout=30000)
    preview = window.pages[2].layout().itemAt(0).widget()
    preview.reject()
    assert window._preview is None
    np.testing.assert_array_equal(before, entry["_mfx"])


def test_changed_bead_subset_refuses_apply_and_reports(workspace, qtbot, monkeypatch):
    dialog, _state = workspace
    entry = dataset_items(dialog.parsed)[0][1]
    original = entry["_mfx"].copy()
    window = open_tool(dialog, qtbot)
    window.preview_drift()
    qtbot.waitUntil(lambda: dialog._preview_task is None, timeout=30000)
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *_args: warnings.append(_args[-1]))
    window._beads._on_toggle(12, False)
    window.apply_drift()
    assert len(warnings) == 1 and "[ERROR]" in warnings[0]
    np.testing.assert_array_equal(entry["_mfx"], original)


def test_modeless_shell_uses_existing_views_and_one_bead(workspace, qtbot):
    dialog, _state = workspace
    entry = dataset_items(dialog.parsed)[0][1]
    points = entry["_mbm"]
    entry["_mbm"] = points[points["gri"] == 12]
    window = open_tool(dialog, qtbot)
    assert window.parent() is None and not window.isModal()
    assert window.tabs.count() == 4 and len(window._data[0]["beads"]) == 1
    assert not dialog._beads_drift_btn.isVisible()
    snapshot = copy.deepcopy(entry.get("drift_correction"))
    window.close()
    assert entry.get("drift_correction") == snapshot


def test_alignment_matches_existing_solver_and_selected_subset(workspace):
    from minflux_viewer.core.bead_alignment import TRANSFORM_RIGID_XY_Z, align_channels_from_arrays
    from minflux_viewer.msr.session import state_namespace_for
    from minflux_viewer.msr.session_alignment import AlignmentSession

    dialog, _state = workspace
    parsed = copy.deepcopy(dialog.parsed)
    first = parsed["datasets"][0]
    second = copy.deepcopy(first)
    second["entry_key"] = "obf:99"
    second["obf_stack_index"] = 99
    second["did"] = "independent-channel"
    second["display_name"] = "moving"
    second["_mbm"]["xyz"] += np.array([3e-8, -4e-8, 2e-8])
    parsed["datasets"].append(second)
    entries = dataset_items(parsed)
    keys = [entry[0] for entry in entries]
    assert len(set(keys)) == 2
    selected = set(int(gri) for gri in first["_mbm"]["gri"])
    session = AlignmentSession(parsed, state_namespace_for(parsed), log=lambda _line: None)
    ref, moving = [session._aligned_mbm_points(key) for key in keys]
    expected = align_channels_from_arrays(entries[0][1].get("display_name") or keys[0], ref, "moving", moving,
                                          transform_type=TRANSFORM_RIGID_XY_Z)
    actual = prepare_alignment(parsed, keys, keys[0], selected, TRANSFORM_RIGID_XY_Z, lambda _line: None)[0]
    np.testing.assert_array_equal(actual.matrix_4x4, expected.matrix_4x4)
    np.testing.assert_array_equal(actual.bead_ids, expected.bead_ids)
    assert actual.rmse == expected.rmse


def test_close_during_worker_discards_delivery_without_mutating_source(workspace, qtbot, monkeypatch):
    from minflux_viewer.ui.common import background_tasks

    dialog, _state = workspace
    queued = []
    monkeypatch.setattr(background_tasks, "shared_thread_pool", lambda _name: type("Pool", (), {"start": lambda _self, task: queued.append(task)})())
    entry = dataset_items(dialog.parsed)[0][1]
    before = entry["_mfx"].copy()
    window = dialog._view_mbm()
    qtbot.addWidget(window)
    assert dialog._preview_task is queued[0]
    window.reject()
    assert queued[0].is_cancelled
    queued[0].run()
    qtbot.waitUntil(lambda: dialog._preview_task is None, timeout=10000)
    np.testing.assert_array_equal(before, entry["_mfx"])


def test_combined_alignment_is_displayed_and_saves_current_transform(workspace, qtbot, monkeypatch, tmp_path):
    from PyQt6.QtCore import Qt
    from PyQt6.QtWidgets import QFileDialog

    dialog, _state = workspace
    first = dialog.parsed["datasets"][0]
    second = copy.deepcopy(first)
    second.update(obf_stack_index=99, did="moving-did", display_name="moving")
    second["_mbm"]["xyz"] += np.array([3e-8, -4e-8, 2e-8])
    dialog.parsed["datasets"].append(second)
    window = open_tool(dialog, qtbot)
    window.datasets.item(1).setCheckState(Qt.CheckState.Checked)
    window.refresh()
    qtbot.waitUntil(lambda: dialog._preview_task is None, timeout=30000)
    window.align()
    qtbot.waitUntil(lambda: dialog._preview_task is None, timeout=30000)
    assert window._alignment is not None
    assert window.tabs.currentIndex() == 3
    output = tmp_path / "transform.csv"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_args, **_kwargs: (str(output), "CSV"))
    window._alignment._save_current_transform()
    assert output.exists() and "moving" in output.read_text(encoding="utf-8-sig")
    summary = tmp_path / "beads.csv"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_args, **_kwargs: (str(summary), "CSV"))
    window.save_beads()
    assert summary.exists() and "moving" in summary.read_text(encoding="utf-8-sig")


def test_changed_source_refuses_stale_correction(workspace, qtbot, monkeypatch):
    from pathlib import Path

    dialog, _state = workspace
    window = open_tool(dialog, qtbot)
    entry = dataset_items(dialog.parsed)[0][1]
    original = entry["_mfx"].copy()
    window.preview_drift()
    qtbot.waitUntil(lambda: dialog._preview_task is None, timeout=30000)
    with Path(window.path).open("ab") as stream:
        stream.write(b"external change")
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *_args: warnings.append(_args[-1]))
    window.apply_drift()
    assert len(warnings) == 1 and "[ERROR]" in warnings[0]
    np.testing.assert_array_equal(original, entry["_mfx"])


def test_inactive_source_correction_always_retains_replay_revision(two_sources, qtbot):
    dialog, _state, first, entry, second, _other = two_sources
    inactive, active = dialog._root_path(first), dialog._root_path(second)
    assert dialog._current_path == active
    window = open_tool(dialog, qtbot)
    dialog._source_state.pop(inactive, None)
    window.sources.setCurrentIndex(window.sources.findData(inactive))
    qtbot.waitUntil(lambda: dialog._preview_task is None, timeout=30000)
    window.preview_drift()
    qtbot.waitUntil(lambda: dialog._preview_task is None, timeout=30000)
    window.apply_drift()
    assert dialog._current_path == active
    state = dialog._source_state[inactive]
    assert state["revision"] == list(dialog._parsed_sources[inactive]["source_revision"])
    assert state["corrections"] and entry.get("drift_correction")


def test_closed_tool_releases_retained_undo_coordinate_buffers(workspace, qtbot):
    import gc
    import weakref

    from minflux_viewer.ui.common.qt_lifecycle import qobject_alive

    dialog, _state = workspace
    window = open_tool(dialog, qtbot)
    window.preview_drift()
    qtbot.waitUntil(lambda: dialog._preview_task is None, timeout=30000)
    previous = weakref.ref(window._preview[2][0]["preview"]["previous"])
    window.apply_drift()
    assert previous() is not None
    window.close()
    qtbot.waitUntil(lambda: not qobject_alive(window), timeout=10000)
    gc.collect()
    assert previous() is None
    assert dialog._mbm_workspace is None
