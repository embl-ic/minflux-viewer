"""The optional second pass of the image methods: leave out flagged particles
(score outliers, shifts at the limit) so they shape no reference; off by
default; never against a fit table's own accepted rows."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pytestqt")

from tests.test_particle_average_dialog import _image_dialog, _rerun_button, _table  # noqa: E402


def _assisted(qtbot, monkeypatch, parts):
    """The NPC-assisted method (a stable, 8-fold reference) without the ring
    preparation, so the planted ring is judged by its score, not the NPC check."""
    dlg, pool, made = _image_dialog(qtbot, monkeypatch, parts, ring=False)
    dlg._method.setCurrentIndex(dlg._method.findData("npc_free"))
    dlg._tilt_correct.setChecked(False)
    dlg._iters.setValue(10)
    return dlg, pool, made


def _particles():
    from minflux_viewer.core.particle_set import ParticleData
    from tests.npc_synthetic import make_set

    pores = [P for P, _t, _x in make_set(9, seed=8, occupancy=0.8)]
    rng = np.random.default_rng(5)
    t = rng.uniform(0, 2 * np.pi, 160)               # a ring of half the pore radius
    stray = np.column_stack([20 * np.cos(t) + rng.normal(0, 3, 160),
                             20 * np.sin(t) + rng.normal(0, 3, 160), rng.normal(0, 10, 160)])
    return [ParticleData(points=P, tid=np.arange(len(P)), source="acq", roi_name=f"p{i}")
            for i, P in enumerate([*pores, stray])]


def test_off_by_default_the_outlier_is_only_flagged(qtbot, monkeypatch):
    dlg, _pool, made = _assisted(qtbot, monkeypatch, _particles())
    assert not dlg._second_outliers.isChecked() and not dlg._second_limit.isChecked()
    dlg._run()
    rows = _table(qtbot, dlg)._rows
    assert rows[-1]["accepted"] and rows[-1]["score_outlier"] == "yes"
    record = made[-1][1]["run_record"]
    assert "second_pass" not in record
    assert record["settings"]["second_pass"] == {"score_outliers": False, "at_limit": False}
    assert record["score_outlier_rule"]["available"]
    assert record["run_summary"]["score_outliers"] == 1


def test_the_second_pass_leaves_the_outlier_out_of_the_reference(qtbot, monkeypatch):
    from minflux_viewer.analysis import particle_average as pa

    parts = _particles()
    dlg, _pool, made = _assisted(qtbot, monkeypatch, parts)
    calls = []
    real = pa.average_particles

    def spy(*a, **kw):
        calls.append(dict(kw.get("exclude") or {}))
        return real(*a, **kw)

    monkeypatch.setattr(pa, "average_particles", spy)
    dlg._second_outliers.setChecked(True)
    dlg._run()
    rows = _table(qtbot, dlg)._rows
    n = len(parts)
    assert calls == [{}, {n - 1: "score outlier (first pass)"}]   # a real second run
    assert not rows[-1]["accepted"] and rows[-1]["qc"] == "score outlier (first pass)"
    assert all(r["accepted"] for r in rows[:-1])
    pts, kw = made[-1]
    assert pts.shape[0] == sum(p.n_locs for p in parts[:-1])
    second = kw["run_record"]["second_pass"]
    assert second["requested"] == {"score_outliers": True, "at_limit": False}
    assert second["left_out"] == {str(n): "score outlier (first pass)"}
    assert second["first_pass"]["n_accepted"] == n
    assert "second pass without 1 flagged particle(s)" in kw["run_record"]["result"]


def test_a_table_re_run_never_leaves_out_a_row_the_table_accepts(qtbot, monkeypatch):
    parts = _particles()
    dlg, _pool, made = _assisted(qtbot, monkeypatch, parts)
    dlg._run()                                     # flags only: the outlier stays accepted
    first = _table(qtbot, dlg)
    assert first.accepted_flags()[-1] is True
    dlg._second_outliers.setChecked(True)
    _rerun_button(first).click()
    rows = _table(qtbot, dlg)._rows
    assert rows[-1]["accepted"]
    assert made[-1][1]["run_record"]["second_pass"]["left_out"] == {}


@pytest.mark.parametrize("method", [None, "template"])
def test_the_limit_pass_leaves_out_exactly_the_rows_at_the_limit(qtbot, monkeypatch, method):
    """With the template method the shifts are refined (on by default): the flag,
    and so the exclusion, is the returned shift's."""
    from minflux_viewer.analysis import particle_average as pa

    parts = _particles()[:9]                       # the pores, with the ring preparation
    dlg, _pool, made = _image_dialog(qtbot, monkeypatch, parts, ring=True)
    if method is not None:
        dlg._method.setCurrentIndex(dlg._method.findData(method))
        assert dlg._subpixel.isChecked()
    dlg._ring_max_shift.setValue(4.0)              # a 4 nm window: any non-zero lag is at it
    results = []
    real = pa.average_particles

    def spy(*a, **kw):
        res = real(*a, **kw)
        results.append(res)
        return res

    monkeypatch.setattr(pa, "average_particles", spy)
    dlg._second_limit.setChecked(True)
    dlg._run()
    first = results[0]["table"]
    field = pa._Field(dlg._box_size.value(), dlg._pixel.value(), None, 4.0)
    assert all(bool(r["at_limit"]) == field.at_limit(r["dx"] / field.px, r["dy"] / field.px)
               for r in first)                     # the flag is the returned shift's
    at_limit = {i for i, r in enumerate(first) if r["accepted"] and r["at_limit"]}
    if method is None:
        assert at_limit and len(at_limit) < len(parts)  # the case is not vacuous
    else:
        # the refinement ran (shifts off the pixel grid); crossing the band itself
        # is covered with constructed cases in test_particle_subpixel.py
        assert any(abs(r["dx"] / field.px - round(r["dx"] / field.px)) > 1e-6 for r in first)
    second = made[-1][1]["run_record"]["second_pass"]
    assert second["requested"] == {"score_outliers": False, "at_limit": True}
    assert set(second["left_out"]) == {str(i + 1) for i in at_limit}
    rows = _table(qtbot, dlg)._rows
    assert {i for i, r in enumerate(rows) if r["qc"] == "shift at the search limit (first pass)"} \
        == at_limit
