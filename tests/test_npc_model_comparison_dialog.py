"""The model fit's optional model comparison in the Particle Average dialog:
off by default, recorded with the result, never changing acceptance."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pytestqt")

from tests.test_particle_average_dialog import _image_dialog, _table  # noqa: E402


def _pores():
    from minflux_viewer.core.particle_set import ParticleData
    from tests.npc_synthetic import make_npc

    return [ParticleData(points=P, tid=t, source="acq", roi_name=f"p{s}")
            for s in (21, 22, 23) for P, t, _x in [make_npc(occupancy=0.9, blinks=4, seed=s)]]


@pytest.mark.parametrize("compare", [False, True])
def test_the_model_comparison_option_is_recorded(qtbot, monkeypatch, compare):
    dlg, _pool, made = _image_dialog(qtbot, monkeypatch, _pores(), ring=False)
    dlg._method.setCurrentIndex(dlg._method.findData("geomfit"))
    assert not dlg._geom_compare.isChecked()                  # off by default
    dlg._geom_compare.setChecked(compare)
    dlg._run()
    rows = _table(qtbot, dlg)._rows
    record = made[-1][1]["run_record"]
    assert record["settings"]["model_comparison"] is compare
    accepted = [r for r in rows if r["accepted"]]
    assert accepted and all(isinstance(r["occupied_corners"], int) for r in accepted)
    assert all(r["occupancy_from"] == "trace centroids" for r in accepted)
    if compare:
        summary = record["model_comparison"]
        assert summary["compared"] == len(accepted)
        assert summary["population_evidence_available"] is False
        assert not any("sum" in key for key in summary)
        assert all(r["model_pref"] for r in accepted)
        assert "model comparison (AICc)" in record["result"]
        assert "alternatives compared: one ring, 8-fold " in record["result"]
        assert "not a test over independent pores" in record["result"]
        assert "summed" not in record["result"]
    else:
        assert "model_comparison" not in record
        assert all(r["model_pref"] == "" and np.isnan(r["d_aicc_one_ring"]) for r in rows)


def test_occupancy_is_counted_on_trace_centroids_with_trace_grouping_off(qtbot, monkeypatch):
    """The likelihood may fit raw localizations; corner support is still counted
    per trace, the same as with grouping on."""
    counts = {}
    for grouping in (True, False):
        dlg, _pool, _made = _image_dialog(qtbot, monkeypatch, _pores(), ring=False)
        dlg._method.setCurrentIndex(dlg._method.findData("geomfit"))
        dlg._geom_group.setChecked(grouping)
        dlg._run()
        rows = _table(qtbot, dlg)._rows
        assert all(r["occupancy_from"] == "trace centroids" for r in rows
                   if r["occupied_corners"] is not None)
        counts[grouping] = [r["occupied_corners"] for r in rows if r["accepted"]]
    assert counts[True] and counts[False]
