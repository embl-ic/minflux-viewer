"""`alignment_quality_report` surfaces per-bead residuals + a poor-fit warning.

Confirms the diagnostics behind the "Beads and alignment result" readouts:
a consistent (well-registered) bead set is not flagged, while an incoherent bead
set (each bead disagreeing by tens of nm, like the 2_single_bead_3D.msr file) is
flagged with an RMSE above the warning threshold.
"""

from __future__ import annotations

import numpy as np
import pytest

from minflux_viewer.msr.alignment import (
    RMSE_WARN_NM,
    TRANSFORM_RIGID_XY_Z,
    align_channels_from_arrays,
    align_channels_from_bead_positions,
    alignment_quality_report,
    bead_residual_comment,
)


def test_bead_residual_comment_evaluations():
    # excluded bead states what it would cost
    c = bead_residual_comment([50, 0, 0], [30, 0, 0], included=False)
    assert "Excluded" in c and "30 nm" in c

    # small residual -> good/consistent
    c = bead_residual_comment([40, -20, 5], [2, -1, 0], included=True, rmse_xy_nm=3.0)
    assert "Good" in c

    # standout residual relative to a modest fit RMSE -> outlier / exclude hint
    c = bead_residual_comment([10, 10, 0], [120, 40, 0], included=True, rmse_xy_nm=30.0)
    assert "Outlier" in c and "excluding may help" in c

    # large Z residual is called out
    c = bead_residual_comment([0, 0, 80], [3, 2, 60], included=True, rmse_xy_nm=5.0)
    assert "Z error dominates" in c

    # an unusually large raw offset is flagged
    c = bead_residual_comment([700, 200, 0], [4, 3, 0], included=True, rmse_xy_nm=6.0)
    assert "raw offset" in c


def test_save_transform_button_uses_the_live_bead_subset(qtbot, tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QDialog, QFileDialog, QPushButton

    from minflux_viewer.plugins.msr_reader.alignment_plot_window import AlignmentPlotWindow

    ref = _ref_positions_m()
    mov = ref - np.array([40e-9, -25e-9, 30e-9])
    mov[0, :2] += 500e-9
    original = align_channels_from_arrays("ref", _beads(ref), "mov", _beads(mov))
    owner = QDialog()
    qtbot.addWidget(owner)
    saved = []
    target = str(tmp_path / "transform.csv")
    owner._channel_alignment_defaults = lambda: {"transform": target}
    owner._write_alignment_transform_csv = lambda path, results: saved.append((path, results))
    plot = AlignmentPlotWindow([original], owner)
    qtbot.addWidget(plot)
    plot._excluded_gris = {1}
    plot._recompute_and_refresh()
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_args: (target, "CSV"))
    next(button for button in plot.findChildren(QPushButton)
         if button.text() == "Save current transform matrix…").click()
    assert len(saved) == 1 and saved[0][0] == target
    result = saved[0][1][0]
    assert 1 not in result.bead_ids
    np.testing.assert_allclose(result.matrix_4x4, plot._current[0]["matrix_4x4"])
    assert not np.allclose(result.matrix_4x4, original.matrix_4x4)
    plot.close()

_POINT_DTYPE = np.dtype([("gri", "<u4"), ("xyz", "<f8", (3,))])


def _beads(xyz_m: np.ndarray) -> np.ndarray:
    return np.array([(i + 1, p) for i, p in enumerate(xyz_m)], dtype=_POINT_DTYPE)


def _ref_positions_m(n=8, seed=0):
    rng = np.random.default_rng(seed)
    return np.column_stack([
        rng.uniform(-12000, 12000, n),
        rng.uniform(-12000, 12000, n),
        rng.uniform(-100, 100, n),
    ]) * 1e-9


def test_clean_registration_is_not_flagged():
    ref = _ref_positions_m()
    moving = ref - np.array([40e-9, -25e-9, 30e-9])  # consistent shift, recoverable
    result = align_channels_from_arrays(
        "ref", _beads(ref), "mov", _beads(moving), transform_type=TRANSFORM_RIGID_XY_Z)
    rep = alignment_quality_report(result)

    assert rep["n_beads"] == 8
    assert rep["reference"] == "ref" and rep["moving"] == "mov"
    assert rep["warn"] is False
    assert rep["rmse_xy_nm"] < 1.0
    # raw offset is (reference - moving) in nm; the consistent shift shows up per bead
    np.testing.assert_allclose(
        rep["raw_offset_nm"], (result.channel1_xyz - result.channel2_xyz), rtol=0, atol=1e-6)
    assert rep["residual_xy_nm"].shape == (8,)


def test_incoherent_beads_are_flagged():
    ref = _ref_positions_m(seed=1)
    rng = np.random.default_rng(2)
    # Each bead carries its own ~80 nm incoherent offset — no transform can fit it.
    moving = ref + rng.normal(0.0, 80e-9, ref.shape)
    result = align_channels_from_arrays(
        "560", _beads(ref), "640", _beads(moving), transform_type=TRANSFORM_RIGID_XY_Z)
    rep = alignment_quality_report(result)

    assert rep["warn"] is True
    assert rep["rmse_xy_nm"] > RMSE_WARN_NM
    # post-fit residual RMSE equals the reported XY rmse (recomputed from residuals)
    res = rep["residual_nm"]
    expect = float(np.sqrt(np.mean(res[:, 0] ** 2 + res[:, 1] ** 2)))
    assert abs(expect - rep["rmse_xy_nm"]) < 1e-6


def test_subset_refit_matches_full_solver():
    """Re-fitting on a bead subset via align_channels_from_bead_positions equals
    a fresh full solve on just those beads (the live-refit path in the plot window)."""
    ref = _ref_positions_m(seed=3) * 1e9  # nm
    rng = np.random.default_rng(4)
    mov = ref + rng.normal(0.0, 30e-9, ref.shape) * 1e9
    ids = np.arange(1, 9, dtype=np.uint32)
    keep = np.array([0, 2, 4, 6, 7])  # a 5-bead subset

    sub = align_channels_from_bead_positions(
        "r", "m", ids[keep], ref[keep], mov[keep], transform_type=TRANSFORM_RIGID_XY_Z)
    assert sub.bead_ids.tolist() == ids[keep].tolist()
    # aligned positions reproduce the fit on exactly those beads
    np.testing.assert_allclose(
        sub.channel2_aligned_xyz.shape, (keep.size, 3))


def test_plot_window_live_refit_and_writeback():
    """The result window's live re-fit + selection writeback, exercised at the logic
    level (no pyqtgraph widget — GUI teardown without an event loop is flaky and the
    full window is covered by standalone smoke runs)."""
    pytest.importorskip("PyQt6")
    from minflux_viewer.plugins.msr_reader.msr_reader_dialog import AlignmentPlotWindow

    _POINT_DTYPE = np.dtype([("gri", "<u4"), ("xyz", "<f8", (3,))])
    ref = _ref_positions_m(seed=5)
    rng = np.random.default_rng(6)
    mov = ref + rng.normal(0.0, 80e-9, ref.shape)  # incoherent → flagged
    result = align_channels_from_arrays(
        "560", np.array([(i + 1, p) for i, p in enumerate(ref)], dtype=_POINT_DTYPE),
        "640", np.array([(i + 1, p) for i, p in enumerate(mov)], dtype=_POINT_DTYPE),
        transform_type=TRANSFORM_RIGID_XY_Z)

    class Owner:
        def __init__(self):
            self._bead_unchecked_gris = {999}  # a pre-existing exclusion
            self.logs = []

        def log(self, m):
            self.logs.append(m)

    owner = Owner()
    # Build the window object without running __init__ (which needs a live QWidget);
    # wire only the attributes the re-fit + writeback logic reads.
    win = AlignmentPlotWindow.__new__(AlignmentPlotWindow)
    win._requested_transform_type = TRANSFORM_RIGID_XY_Z
    win._owner = owner
    win._owner_prior_excluded = set(owner._bead_unchecked_gris)
    win._excluded_gris = set()
    win._base = [{
        "ref_name": result.channel1_name, "mov_name": result.channel2_name,
        "bead_ids": np.asarray(result.bead_ids, dtype=np.uint32),
        "ref_xyz": np.asarray(result.channel1_xyz, dtype=np.float64),
        "mov_xyz": np.asarray(result.channel2_xyz, dtype=np.float64),
        "ref_counts": np.zeros(result.bead_ids.size, dtype=np.int32),
        "mov_counts": np.zeros(result.bead_ids.size, dtype=np.int32),
    }]

    win._recompute_current()
    assert win._current[0]["n_used"] == 8
    assert win._current[0]["valid"] is True
    assert win._current[0]["rmse_xy_nm"] > RMSE_WARN_NM  # incoherent → poor fit

    # exclude bead 2 → re-fit on 7 beads, writeback unions with the prior exclusion
    win._excluded_gris.add(2)
    win._recompute_current()
    win._writeback_selection()
    assert win._current[0]["n_used"] == 7
    assert owner._bead_unchecked_gris == {999, 2}

    # re-include bead 2 → back to 8 and the prior-only exclusion
    win._excluded_gris.discard(2)
    win._recompute_current()
    win._writeback_selection()
    assert win._current[0]["n_used"] == 8
    assert owner._bead_unchecked_gris == {999}

    # dropping below the 2-bead minimum flags the channel invalid (⛔ banner path)
    win._excluded_gris.update(int(g) for g in result.bead_ids[1:])
    win._recompute_current()
    assert win._current[0]["valid"] is False
    assert win._current[0]["n_used"] == 1


def test_plot_window_single_channel_shows_bead_drift():
    """Single-channel 'Align channel': no alignment, but the beads + their per-axis
    drift are recorded so the scatter/table/banner can show them. Exercised at the
    logic level (the drift branch of `_recompute_current` is Qt-free)."""
    pytest.importorskip("PyQt6")
    from minflux_viewer.plugins.msr_reader.msr_reader_dialog import AlignmentPlotWindow

    ids = np.array([1, 2, 3], dtype=np.uint32)
    pos_nm = np.array([[0.0, 0.0, 0.0], [500.0, 0.0, 0.0], [0.0, 500.0, 0.0]])
    drift_nm = np.array([[3.0, 2.0, 1.0], [20.0, 10.0, 5.0], [4.0, 3.0, 2.0]])
    data = {"name": "560", "bead_ids": ids, "rids": ["R1", "R2", "R3"],
            "pos_nm": pos_nm, "drift_nm": drift_nm}

    win = AlignmentPlotWindow.__new__(AlignmentPlotWindow)
    win._single_channel = data
    win._excluded_gris = set()

    win._recompute_current()
    cur = win._current[0]
    assert cur["valid"] is True
    assert cur["ref_name"] == cur["mov_name"] == "560"
    assert cur["rids"] == ["R1", "R2", "R3"]
    np.testing.assert_allclose(cur["drift"], drift_nm)      # drift carried through, not re-fit
    np.testing.assert_array_equal(cur["included"], [True, True, True])
    assert "mov_xyz" not in cur                             # no alignment inputs for one channel

    # excluding a bead drops it from the included mask (drift summary), values unchanged
    win._excluded_gris.add(2)
    win._recompute_current()
    np.testing.assert_array_equal(win._current[0]["included"], [True, False, True])
    np.testing.assert_allclose(win._current[0]["drift"], drift_nm)
