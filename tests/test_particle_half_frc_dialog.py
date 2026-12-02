"""Particle-half FRC uses the table's own run and admitted background work."""

from types import SimpleNamespace

import numpy as np
import pytest

from minflux_viewer.analysis import particle_stats as ps
from minflux_viewer.core.app_state import AppState
from minflux_viewer.ui.analysis.particle_average_dialog import ParticleAverageWindow
from tests.test_particle_average_dialog import _budget, _free_context, _geomfit_context, _run_now


def _context(method):
    ctx = _geomfit_context(10) if method == "geomfit" else _free_context(10)
    ctx["method"] = method
    ctx["run_id"] = "table-run"
    if method == "template":
        ctx["ptransforms"] = [np.eye(4) for _ in ctx["particles"]]
    if method == "npc_free":
        ctx["provenance"]["settings"]["reference_symmetry"] = 8
    return ctx


@pytest.mark.parametrize("method", ["geomfit", "template", "free", "npc_free"])
def test_every_method_reserves_fine_grid_before_submission_and_records_and_plots(qtbot, monkeypatch, method):
    made, observed = {}, []
    owner = SimpleNamespace(add_particle_average_dataset=lambda *a, **k: None,
                            add_particle_average_overlay=lambda ch, **kw: made.update(ch=ch, **kw))
    dlg = ParticleAverageWindow(AppState(), owner=owner)
    qtbot.addWidget(dlg)
    budget = _budget(monkeypatch, 64 * 1024**3)
    real = ps.half_frc

    def spy(*args, **kw):
        observed.append((budget.reserved_bytes, kw["pixel_nm"]))
        return real(*args, **kw)

    monkeypatch.setattr(ps, "half_frc", spy)
    pool = _run_now(monkeypatch)
    ctx = _context(method)
    dlg._insp = _geomfit_context(3)       # a later run cannot replace the table's context
    dlg._split_half(list(range(10)), ctx=ctx)
    assert len(pool.started) == 1 and len(observed) == 1
    size, pixel = observed[0]
    assert size >= ps.half_frc_bytes(150) and pixel == 1.0
    assert budget.reserved_bytes == 0 and pool.leases[0]._released
    result = made["run_record"]["split_half"]
    assert result["from_run"] == "table-run" and result["n_groups"] == 10
    assert result["independence"]["established"]
    frc = result["frc"]
    assert frc["pixel_size_nm"] <= 1.0 and frc["freq_inv_nm"] and frc["frc_mean"]
    assert len(frc["freq_inv_nm"]) == len(frc["frc_mean"])
    assert "XY FRC" in dlg._status.text()
    assert ("optimistic" in result["frc_note"]) == (method in ("free", "npc_free"))
    assert ("registration_b_onto_a" in result) == (method in ("free", "npc_free"))
    win = dlg._half_frc_win
    assert win.isVisible() and win.parent() is None
    win.close()


@pytest.mark.parametrize("method", ["geomfit", "template", "free", "npc_free"])
def test_all_methods_refuse_tiny_budget_before_work(qtbot, monkeypatch, method):
    dlg = ParticleAverageWindow(AppState())
    qtbot.addWidget(dlg)
    pool = _run_now(monkeypatch)
    budget = _budget(monkeypatch, 1, 1)
    dlg._split_half(list(range(10)), ctx=_context(method))
    assert not pool.started and budget.reserved_bytes == 0
    assert "admission refused" in dlg._status.text()


@pytest.mark.parametrize("outcome", ["failed", "cancelled"])
def test_fixed_method_frc_releases_on_failure_and_cancel(qtbot, monkeypatch, outcome):
    dlg = ParticleAverageWindow(AppState())
    qtbot.addWidget(dlg)
    budget = _budget(monkeypatch, 64 * 1024**3)
    pool = _run_now(monkeypatch, before=(lambda t: t.cancel()) if outcome == "cancelled" else None)

    def fail(*a, **k):
        assert budget.reserved_bytes > 0
        raise RuntimeError("FRC failed deliberately")

    monkeypatch.setattr(ps, "half_frc", fail)
    dlg._split_half(list(range(10)), ctx=_context("geomfit"))
    assert len(pool.started) == 1 and pool.leases[0]._released
    assert budget.reserved_bytes == 0 and dlg._task is None and dlg._run_btn.isEnabled()
    assert ("deliberately" if outcome == "failed" else "cancelled") in dlg._status.text()


def test_fine_frc_runs_on_a_worker_thread_with_queued_delivery(qtbot, monkeypatch):
    import threading

    made, threads, retained = {}, [], []

    def overlay(ch, **kw):
        retained.append(dlg._task is not None)
        made.update(ch=ch, **kw)

    owner = SimpleNamespace(add_particle_average_dataset=lambda *a, **k: None,
                            add_particle_average_overlay=overlay)
    dlg = ParticleAverageWindow(AppState(), owner=owner)
    qtbot.addWidget(dlg)
    _budget(monkeypatch, 64 * 1024**3)
    real, gui_thread = ps.half_frc, threading.get_ident()

    def spy(*a, **kw):
        threads.append(threading.get_ident())
        return real(*a, **kw)

    monkeypatch.setattr(ps, "half_frc", spy)
    dlg._split_half(list(range(10)), ctx=_context("geomfit"))
    qtbot.waitUntil(lambda: bool(made), timeout=10000)
    qtbot.waitUntil(lambda: dlg._task is None)
    assert len(threads) == 1 and threads[0] != gui_thread
    assert retained == [True]             # queued finished still has a live runnable
    qtbot.addWidget(dlg._half_frc_win)
