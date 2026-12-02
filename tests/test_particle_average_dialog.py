"""
Particle Average dialog — ROI collection.

Regression: detection boxes are commonly made on a **processed copy** of the
data (aggregated + convolved) and then applied to the source dataset or a
DCR-separated channel of it, which has a *different* ``dataset_idx``. The dialog
must still offer those boxes (the earlier ``dataset_idx == active`` filter hid
them, leaving the particle list empty).
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pytestqt")


def _dataset_with_cluster():
    from minflux_viewer.core.dataset import AttrStore, DataProp, FileInfo, MinfluxDataset

    rng = np.random.default_rng(0)
    inside = rng.uniform(400, 500, size=(40, 2))          # inside the [400..500] box
    outside = rng.uniform(0, 200, size=(40, 2))
    xy = np.vstack([inside, outside])
    n = xy.shape[0]
    z = rng.normal(300, 10, n)
    attrs = AttrStore({
        "loc_x": xy[:, 0] * 1e-9, "loc_y": xy[:, 1] * 1e-9, "loc_z": z * 1e-9,
        "tid": np.repeat(np.arange(n // 2), 2).astype(float),
        "efo": rng.normal(8e4, 1e3, n), "ftr": np.ones(n, bool),
    })
    prop = DataProp(num_loc=n, num_itr=1, num_dim=3, num_traces=n // 2,
                    trace_idx=np.zeros((n // 2, 2), int),
                    num_loc_per_trace=np.full(n // 2, 2),
                    attr_names=["loc_x", "loc_y", "loc_z", "tid", "efo", "ftr"])
    return MinfluxDataset(file=FileInfo(name="synth.mat", folder="/tmp"), prop=prop, attr=attrs)


def _detection_box(name="det-1", from_dataset_idx=999):
    from minflux_viewer.core.roi import RoiRecord
    rec = RoiRecord.create("rectangle", {"bounds": [400, 400, 100, 100], "angle": 0.0}, name=name)
    rec.context = {"dataset_idx": from_dataset_idx, "source": "conv_segmentation"}
    return rec


def _overlay_two_channels():
    """Two distinctly-named datasets sharing an overlay id, each with a cluster in
    the [400..500] box (like the two channels of a DCR separation)."""
    from minflux_viewer.core.dataset import FileInfo
    d0 = _dataset_with_cluster()
    d1 = _dataset_with_cluster()
    d0.file = FileInfo(name="chA", folder="/tmp")
    d1.file = FileInfo(name="chB", folder="/tmp")
    oid = "overlay:test:abc"
    for order, d in enumerate((d0, d1), start=1):
        lut = "Red" if order == 1 else "Green"
        d.state["overlay_id"] = oid
        d.state["overlay_order"] = order
        d.state["render_channel_lut"] = lut
        d.state["overlay_lut"] = lut
    return d0, d1


def test_geomfit_multichannel_option_available_for_overlay(qtbot):
    """The 'Combine overlay channels' option now also applies to the NPC two-ring
    (geomfit) method: it collects the other channel and is active for geomfit."""
    from minflux_viewer.core.app_state import AppState
    from minflux_viewer.ui.analysis.particle_average_dialog import ParticleAverageWindow

    d0, d1 = _overlay_two_channels()
    state = AppState()
    state.add_dataset(d0)
    state.add_dataset(d1)
    state.set_active(0)                                        # channel 0 = reference
    state.rois.add(_detection_box(from_dataset_idx=0))

    dlg = ParticleAverageWindow(state)
    qtbot.addWidget(dlg)

    dlg._method.setCurrentIndex(dlg._method.findData("geomfit"))
    dlg._multichannel.setChecked(True)
    dlg._collect()

    assert len(dlg._particles) >= 1
    assert len(dlg._channel_luts) >= 2                        # both channels captured
    # geomfit now participates in multi-channel replay (was free/template only)
    assert dlg._multichannel_active() is True
    # and the per-particle transforms it exports are replayable
    from minflux_viewer.analysis import npc_geomfit as gf
    res = gf.average_npc_geomfit([np.asarray(p.points, float) for p in dlg._particles],
                                 min_gof=-10.0)
    assert "particle_transforms" in res
    assert len(res["particle_transforms"]) == len(dlg._particles)


def test_npc_template_selects_the_double_ring_axial_correction(qtbot):
    """Choosing the NPC ring template turns on the axial correction with the
    double-ring axis (PCA turns a pore whose rings are far apart on its side);
    the ring options show only for that axis."""
    from minflux_viewer.core.app_state import AppState
    from minflux_viewer.ui.analysis.particle_average_dialog import ParticleAverageWindow

    dlg = ParticleAverageWindow(AppState())
    qtbot.addWidget(dlg)
    assert dlg._tilt_axis.currentData() == "plane"
    assert not dlg._ring_box.isVisibleTo(dlg)

    dlg._method.setCurrentIndex(dlg._method.findData("template"))
    dlg._geom_combo.setCurrentIndex(dlg._geom_combo.findData("npc"))
    assert dlg._tilt_correct.isChecked()
    assert dlg._tilt_axis.currentData() == "ring"
    assert dlg._ring_box.isVisibleTo(dlg)

    dlg._tilt_axis.setCurrentIndex(dlg._tilt_axis.findData("plane"))
    assert not dlg._ring_box.isVisibleTo(dlg)
    labels = [dlg._method.itemText(i) for i in range(dlg._method.count())]
    assert not any("unbiased" in t.lower() for t in labels)


def test_boxes_from_a_processed_copy_are_offered_and_extracted(qtbot):
    from minflux_viewer.core.app_state import AppState
    from minflux_viewer.ui.analysis.particle_average_dialog import ParticleAverageWindow

    state = AppState()
    state.add_dataset(_dataset_with_cluster())
    state.set_active(0)
    # box was detected on a *different* dataset index (the aggregated copy).
    state.rois.add(_detection_box(from_dataset_idx=999))

    dlg = ParticleAverageWindow(state)
    qtbot.addWidget(dlg)

    # offered despite the mismatched dataset_idx (regression: was filtered out)
    assert len(dlg._box_records()) == 1
    dlg._refresh_rois()
    assert dlg._roi_list.count() == 1

    # and extraction from the active dataset succeeds across datasets
    dlg._collect()
    assert len(dlg._particles) == 1
    assert dlg._particles[0].n_locs == 40                 # the 40 in-box localizations


def test_admission_refusal_precedes_particle_copying_or_grouping(qtbot, monkeypatch):
    from types import SimpleNamespace

    from minflux_viewer.core import job_resources
    from minflux_viewer.core.app_state import AppState
    from minflux_viewer.ui.analysis.particle_average_dialog import ParticleAverageWindow

    state = AppState()
    state.add_dataset(_dataset_with_cluster())
    state.rois.add(_detection_box())
    owner = SimpleNamespace(add_particle_average_dataset=lambda *args, **kwargs: None)
    dlg = ParticleAverageWindow(state, owner=owner)
    qtbot.addWidget(dlg)
    dlg._collect()
    assert dlg._particles
    monkeypatch.setattr(job_resources, "JOB_RESOURCES", job_resources.JobResources(1, 1))
    monkeypatch.setattr(dlg, "_grouped_points", lambda *args: pytest.fail("allocated before admission"))
    dlg._run()
    assert dlg._task is None
    assert "admission refused" in dlg._status.text()


def test_msr_pair_goes_through_the_canonical_msr_reader(qtbot, monkeypatch):
    from minflux_viewer.core.app_state import AppState
    from minflux_viewer.msr import quick_open
    from minflux_viewer.ui.analysis.particle_average_dialog import ParticleAverageWindow

    dlg = ParticleAverageWindow(AppState())
    qtbot.addWidget(dlg)
    a, b = _dataset_with_cluster(), _dataset_with_cluster()
    seen = []
    monkeypatch.setattr(quick_open, "load_viewer_msr",
                        lambda path, prefs=None, log=None: seen.append(str(path)) or [a])
    assert dlg._load_pair_dataset("acq.msr") is a and seen == ["acq.msr"]
    monkeypatch.setattr(quick_open, "load_viewer_msr", lambda path, prefs=None, log=None: [a, b])
    monkeypatch.setattr(dlg, "_choose_msr_dataset", lambda path, datasets: datasets[1])
    assert dlg._load_pair_dataset("acq.MSR") is b             # several: the user's choice
    monkeypatch.setattr(dlg, "_choose_msr_dataset", lambda path, datasets: None)
    assert dlg._load_pair_dataset("acq.msr") is None          # choice cancelled
    monkeypatch.setattr(quick_open, "load_viewer_msr", lambda path, prefs=None, log=None: [])
    with pytest.raises(ValueError, match="no MINFLUX dataset"):
        dlg._load_pair_dataset("acq.msr")


def test_a_saved_table_carries_the_run_record_beside_it(qtbot, tmp_path):
    import json

    from minflux_viewer.ui.analysis.particle_average_dialog import (
        IMAGE_COLS,
        ParticleFitTableWindow,
    )

    base = dict(n_locs=10, angle=0.0, dx=0.0, dy=0.0, tilt=0.0, score=0.5, group=1)
    rows = [dict(base, particle=1, accepted=True, qc="", overlap="shared", shared_pct=100.0,
                 overlaps="#2"),
            dict(base, particle=2, accepted=False, qc="duplicate of #1", overlap="duplicate",
                 shared_pct=100.0, overlaps="#1")]
    win = ParticleFitTableWindow(rows, columns=IMAGE_COLS,
                                 provenance={"method": "free", "settings": {"box_nm": 150.0}})
    qtbot.addWidget(win)
    path = tmp_path / "table.csv"
    win.write_csv(str(path))
    lines = path.read_text(encoding="utf-8").splitlines()
    assert "QC" in lines[0] and "Overlap" in lines[0] and "duplicate of #1" in lines[2]
    record = json.loads((tmp_path / "table.csv.run.json").read_text(encoding="utf-8"))
    assert record["table_accepted"] == [1] and record["settings"] == {"box_nm": 150.0}
    # no record, no sidecar
    plain = ParticleFitTableWindow(rows, columns=IMAGE_COLS)
    qtbot.addWidget(plain)
    plain.write_csv(str(tmp_path / "plain.csv"))
    assert not (tmp_path / "plain.csv.run.json").exists()


def test_the_result_dataset_receives_the_run_record(qtbot):
    from types import SimpleNamespace

    from minflux_viewer.core.app_state import AppState
    from minflux_viewer.ui.analysis.particle_average_dialog import ParticleAverageWindow

    got: dict = {}
    owner = SimpleNamespace(add_particle_average_dataset=lambda pts, **kw: got.update(kw))
    dlg = ParticleAverageWindow(AppState(), owner=owner)
    qtbot.addWidget(dlg)
    dlg._pending = {"method": "free", "n_in": 1, "sources": 1, "particles_snapshot": []}
    prov = {"method": "free", "algorithm_revision": 1, "app_version": "x",
            "module_sha256": {"particle_average": "ab" * 32}}
    dlg._on_done(np.zeros((5, 3)), "template-free", {"provenance": prov})
    assert got["run_record"] is prov


def test_the_controller_keeps_the_run_record_in_the_metadata(qapp):
    from types import SimpleNamespace

    from minflux_viewer.core.app_state import AppState
    from minflux_viewer.ui.controllers import roi_command_controller as controller

    win = SimpleNamespace(_state=AppState(), _show_render=lambda idx: None)
    record = {"method": "template", "settings": {"box_nm": 150.0}}
    idx = controller.add_particle_average_dataset(win, np.random.default_rng(0).normal(0, 30, (50, 3)),
                                                  name="avg", run_record=record)
    ds = win._state.datasets[idx]
    assert ds.metadata["particle_average"] is True
    assert ds.metadata["particle_average_run"] == record


def test_the_ring_preparation_offers_a_shift_limit_and_the_table_its_columns(qtbot):
    from minflux_viewer.core.app_state import AppState
    from minflux_viewer.ui.analysis.particle_average_dialog import (
        _TEXT_COLS,
        IMAGE_COLS,
        ParticleAverageWindow,
    )

    dlg = ParticleAverageWindow(AppState())
    qtbot.addWidget(dlg)
    assert dlg._ring_max_shift.value() == 20.0
    dlg._method.setCurrentIndex(dlg._method.findData("template"))
    dlg._geom_combo.setCurrentIndex(dlg._geom_combo.findData("npc"))
    assert dlg._ring_max_shift.isVisibleTo(dlg)                # part of the ring options
    keys = [k for _label, k, _fmt in IMAGE_COLS]
    for key in ("shift_nm", "at_limit", "ring_radius", "ring_sep", "qc", "flags"):
        assert key in keys
    assert {"at_limit", "flags", "qc"} <= set(_TEXT_COLS)     # not offered to the range filter


def test_the_npc_assisted_method_is_explicit_and_brings_the_ring_preparation(qtbot):
    from PyQt6.QtCore import Qt

    from minflux_viewer.core.app_state import AppState
    from minflux_viewer.ui.analysis.particle_average_dialog import ParticleAverageWindow

    dlg = ParticleAverageWindow(AppState())
    qtbot.addWidget(dlg)
    assert dlg._method.currentData() == "free"                 # the generic method stays default
    i = dlg._method.findData("npc_free")
    assert dlg._method.itemText(i) == "NPC-assisted reference averaging (8-fold)"
    free_tip = dlg._method.itemData(dlg._method.findData("free"), Qt.ItemDataRole.ToolTipRole)
    assert "no symmetry" in free_tip and "one sector" in free_tip
    dlg._method.setCurrentIndex(i)
    assert dlg._image_box.isVisibleTo(dlg) and not dlg._template_box.isVisibleTo(dlg)
    assert dlg._tilt_correct.isChecked() and dlg._tilt_axis.currentData() == "ring"
    assert dlg._use_grouping_for("npc_free") == dlg._image_group.isChecked()


def test_the_table_window_shows_the_summary_and_offers_the_split_half_check(qtbot):
    from PyQt6.QtWidgets import QPushButton

    from minflux_viewer.ui.analysis.particle_average_dialog import (
        IMAGE_COLS,
        ParticleFitTableWindow,
    )

    rows = [dict(particle=i + 1, n_locs=10, angle=0.0, dx=0.0, dy=0.0, score=0.5,
                 accepted=(i != 1), group=i + 1) for i in range(4)]
    got = []
    win = ParticleFitTableWindow(rows, columns=IMAGE_COLS, summary="3 accepted / 4 input",
                                 on_split_half=got.append)
    qtbot.addWidget(win)
    assert win._summary_label.text() == "3 accepted / 4 input"
    button = next(b for b in win.findChildren(QPushButton) if b.text() == "Split-half check")
    button.click()
    assert got == [[0, 2, 3]]                     # the accepted particles, original indices


def _geomfit_context(n_groups):
    from minflux_viewer.analysis import npc_geomfit as gf
    from minflux_viewer.analysis.particle_average import json_ready

    rng = np.random.default_rng(1)
    table, aligned = [], []
    for g in range(n_groups):
        corners = gf.npc_corner_centers(50.0, 50.0, 0.0, 8)
        aligned.append(np.vstack([rng.normal(c, 3.0, (4, 3)) for c in corners]))
        table.append({"particle": g + 1, "accepted": True, "group": g + 1,
                      "overlap_sig": 0, "overlap_unresolved": [],
                      "diameter": 100 + rng.normal(0, 2), "inter": 50 + rng.normal(0, 3)})
    return {"method": "geomfit", "table": table, "aligned": aligned, "particles": aligned,
            "provenance": json_ready({"method": "geomfit", "settings": {}})}


def test_split_half_is_refused_with_too_few_groups_and_makes_an_overlay_otherwise(qtbot):
    from types import SimpleNamespace

    from minflux_viewer.core.app_state import AppState
    from minflux_viewer.ui.analysis.particle_average_dialog import ParticleAverageWindow

    made = {}
    owner = SimpleNamespace(add_particle_average_dataset=lambda *a, **k: None,
                            add_particle_average_overlay=lambda ch, **k: made.update(ch=ch, **k))
    dlg = ParticleAverageWindow(AppState(), owner=owner)
    qtbot.addWidget(dlg)
    dlg._insp = _geomfit_context(5)
    dlg._split_half(list(range(5)))
    assert "unavailable" in dlg._status.text() and not made
    dlg._insp = _geomfit_context(10)
    dlg._split_half(list(range(10)))
    qtbot.waitUntil(lambda: bool(made), timeout=10000)
    assert set(made["ch"]) == {"half A", "half B"}
    assert made["run_record"]["split_half"]["n_groups"] == 10
    assert "image agreement" in dlg._status.text() and "median diameter" in dlg._status.text()
    # A group number without the overlap check's comparison evidence is not
    # independence: no halves.
    made.clear()
    ctx = _geomfit_context(10)
    for row in ctx["table"]:
        del row["overlap_sig"], row["overlap_unresolved"]
    dlg._insp = ctx
    dlg._split_half(list(range(10)))
    assert "unavailable" in dlg._status.text() and "comparison evidence" in dlg._status.text()
    assert not made


class _NowPool:
    """Runs a submitted task at once on this thread, so its signals arrive
    before ``start`` returns; *before(task)* runs first (e.g. to cancel it)."""

    def __init__(self, before=None):
        self.started: list = []
        self.leases: list = []
        self._before = before

    def start(self, task):
        self.started.append(task)
        self.leases.append(task._resource_lease)        # held: release must not need GC
        if self._before is not None:
            self._before(task)
        task.run()


def _run_now(monkeypatch, before=None) -> _NowPool:
    from minflux_viewer.ui.common import background_tasks as bg

    pool = _NowPool(before)
    monkeypatch.setattr(bg, "shared_thread_pool", lambda _name: pool)
    return pool


def _budget(monkeypatch, nbytes, jobs=4):
    """A fresh admission budget. Call it after creating the AppState, which
    configures the shared budget from the preferences."""
    from minflux_viewer.core import job_resources
    from minflux_viewer.ui.common import background_tasks as bg

    res = job_resources.JobResources(nbytes, jobs)
    monkeypatch.setattr(job_resources, "JOB_RESOURCES", res)
    monkeypatch.setattr(bg, "JOB_RESOURCES", res)
    return res


def _free_context(n_groups=10):
    from minflux_viewer.analysis.particle_average import json_ready
    from tests.npc_synthetic import make_set

    pores = [P for P, _t, _x in make_set(n_groups, seed=8, occupancy=0.8)]
    table = [{"particle": i + 1, "accepted": True, "group": i + 1, "overlap_sig": 0,
              "overlap_unresolved": []} for i in range(n_groups)]
    settings = {"box_nm": 150.0, "pixel_nm": 3.0, "n_angles": 8, "sigma_nm": 3.0,
                "n_iter": 2, "tol": 0.0}
    return {"method": "free", "table": table, "particles": pores,
            "provenance": json_ready({"method": "free", "settings": settings})}


def test_split_half_admission_is_refused_before_any_task_exists(qtbot, monkeypatch):
    from types import SimpleNamespace

    from minflux_viewer.analysis import particle_average as pa
    from minflux_viewer.core.app_state import AppState
    from minflux_viewer.ui.analysis.particle_average_dialog import ParticleAverageWindow

    pool = _run_now(monkeypatch)
    monkeypatch.setattr(pa, "average_template_free",
                        lambda *a, **k: pytest.fail("averaged without admission"))
    owner = SimpleNamespace(add_particle_average_dataset=lambda *a, **k: None,
                            add_particle_average_overlay=lambda *a, **k: pytest.fail("overlay"))
    dlg = ParticleAverageWindow(AppState(), owner=owner)
    qtbot.addWidget(dlg)
    tiny = _budget(monkeypatch, 1, 1)
    dlg._insp = _free_context()
    dlg._split_half(list(range(10)))
    assert pool.started == [] and dlg._task is None and dlg._run_btn.isEnabled()
    assert "Split-half check not started" in dlg._status.text()
    assert "admission refused" in dlg._status.text()
    assert tiny.reserved_bytes == 0 and tiny.admitted_jobs == 0


@pytest.mark.parametrize("outcome", ["done", "failed", "cancelled"])
def test_split_half_holds_its_estimate_until_the_task_ends(qtbot, monkeypatch, outcome):
    from types import SimpleNamespace

    from minflux_viewer.analysis import particle_average as pa
    from minflux_viewer.core.app_state import AppState
    from minflux_viewer.ui.analysis.particle_average_dialog import ParticleAverageWindow

    seen: list = []
    real = pa.average_template_free

    def spy(*a, **k):
        seen.append(budget.reserved_bytes)
        if outcome == "failed":
            raise RuntimeError("half failed")
        return real(*a, **k)

    monkeypatch.setattr(pa, "average_template_free", spy)
    pool = _run_now(monkeypatch, before=(lambda t: t.cancel()) if outcome == "cancelled" else None)
    made: dict = {}
    owner = SimpleNamespace(add_particle_average_dataset=lambda *a, **k: None,
                            add_particle_average_overlay=lambda ch, **k: made.update(ch=ch, **k))
    dlg = ParticleAverageWindow(AppState(), owner=owner)
    qtbot.addWidget(dlg)
    budget = _budget(monkeypatch, 64 * 1024**3)
    dlg._insp = _free_context()
    dlg._split_half(list(range(10)))
    assert len(pool.started) == 1
    lease = pool.leases[0]
    assert lease is not None and lease.size > 1024**2           # reserved before submission
    assert lease._released and budget.reserved_bytes == 0 and budget.admitted_jobs == 0
    assert dlg._task is None and dlg._run_btn.isEnabled()
    if outcome == "done":
        assert seen == [lease.size, lease.size]                 # held while both halves ran
        assert set(made["ch"]) == {"half A", "half B"}
    elif outcome == "failed":
        assert seen == [lease.size] and "Split-half check failed: half failed" in dlg._status.text()
    else:
        assert seen == [] and "cancelled" in dlg._status.text() and not made


def _blob_particle(seed, name):
    from minflux_viewer.core.particle_set import ParticleData
    from tests.npc_synthetic import make_npc

    B = make_npc(seed=seed, occupancy=0.0, blob=dict(n_traces=40, sigma=4.0))[0]
    B = B[np.hypot(B[:, 0], B[:, 1]) < 20]
    return ParticleData(points=B, tid=np.arange(B.shape[0]), source="acq", roi_name=name)


def test_an_all_rejected_free_run_keeps_every_row_and_can_be_re_run_by_hand(qtbot, monkeypatch):
    from types import SimpleNamespace

    from PyQt6.QtWidgets import QLabel, QPushButton

    from minflux_viewer.core.app_state import AppState
    from minflux_viewer.ui.analysis.particle_average_dialog import (
        ParticleAverageWindow,
        _digest,
        _fit_input,
    )

    _run_now(monkeypatch)
    made: list = []
    owner = SimpleNamespace(add_particle_average_dataset=lambda pts, **k: made.append((pts, k)))
    dlg = ParticleAverageWindow(AppState(), owner=owner)
    qtbot.addWidget(dlg)
    _budget(monkeypatch, 64 * 1024**3)
    dlg._particles = [_blob_particle(9, "a"), _blob_particle(10, "b")]
    dlg._method.setCurrentIndex(dlg._method.findData("free"))
    dlg._tilt_correct.setChecked(True)
    dlg._tilt_axis.setCurrentIndex(dlg._tilt_axis.findData("ring"))
    dlg._angles.setValue(12)
    dlg._iters.setValue(2)
    dlg._run()
    assert dlg._task is None and made == []
    win = dlg._fit_table_win
    qtbot.addWidget(win)
    rows = win._rows
    assert len(rows) == 2 and all(r["qc"].startswith("compact") for r in rows)
    assert all(r["aligned"] is False and not r["accepted"] for r in rows)
    labels = [lb.text() for lb in win.findChildren(QLabel)]
    assert any("no reference could be learned" in t for t in labels)
    assert any(t.startswith("0 accepted / 2 input") for t in labels)       # the run summary
    status = dlg._status.text()
    assert "all 2 were kept out" in status and "compact (2)" in status
    assert "No reference could be learned" in status and "Re-run with these verdicts" in status
    # Rebuild cannot pool what has no alignment -- and says so.
    win._manual[0] = True
    win._apply_accepted()
    dlg._rebuild_average([0])
    assert "no alignment in this run" in dlg._status.text() and made == []
    # The retry path: re-run with the hand verdict.
    button = next(b for b in win.findChildren(QPushButton)
                  if b.text() == "Re-run with these verdicts")
    button.click()
    assert len(made) == 1
    pts, kw = made[0]
    assert pts.shape[0] == dlg._particles[0].n_locs
    record = kw["run_record"]
    verdicts = record["settings"]["table_verdicts"]
    assert verdicts["from_run"] == win._provenance["run_id"] != record["run_id"]
    assert verdicts["accepted"] == [1] and verdicts["npc_check_waived"] == [1]
    assert verdicts["kept_out"] == {"2": "kept out by the fit table: " + rows[1]["qc"]}
    assert verdicts["accepted_but_kept_out"] == {}
    assert record["run_summary"]["accepted"] == 1 and record["run_summary"]["input"] == 2
    assert record["particles"][0]["points_sha256"] == _digest(dlg._particles[0].points, "<f8")
    assert record["particles"][0]["observations"]["available"] is False
    fit = record["fit_input"]
    assert fit["sha256"] == _fit_input(dlg._grouped_points(fit["trace_grouping"]),
                                       fit["trace_grouping"])["sha256"]
    again = dlg._fit_table_win
    qtbot.addWidget(again)
    assert again._rows[0]["accepted"] and "NPC check waived by verdict (compact" in again._rows[0]["flags"]
    assert not again._rows[1]["accepted"]
    assert again._rows[1]["qc"] == "kept out by the fit table: " + rows[1]["qc"]
    # A changed particle list refuses the old table's verdicts.
    dlg._particles = dlg._particles[:1]
    dlg._rerun_with_verdicts([True, True])
    assert "particle list changed" in dlg._status.text() and len(made) == 1


def _rerun_button(win):
    from PyQt6.QtWidgets import QPushButton

    return next(b for b in win.findChildren(QPushButton) if b.text() == "Re-run with these verdicts")


def _image_dialog(qtbot, monkeypatch, particles, *, ring):
    """A dialog with *particles*, the template-free method (ring preparation
    when *ring*), small search settings, a synchronous pool and a result host
    that records each result dataset."""
    from types import SimpleNamespace

    from minflux_viewer.core.app_state import AppState
    from minflux_viewer.ui.analysis.particle_average_dialog import ParticleAverageWindow

    pool = _run_now(monkeypatch)
    made: list = []
    owner = SimpleNamespace(add_particle_average_dataset=lambda pts, **k: made.append((pts, k)))
    dlg = ParticleAverageWindow(AppState(), owner=owner)
    qtbot.addWidget(dlg)
    _budget(monkeypatch, 64 * 1024**3)
    dlg._particles = list(particles)
    dlg._method.setCurrentIndex(dlg._method.findData("free"))
    dlg._tilt_correct.setChecked(ring)
    if ring:
        dlg._tilt_axis.setCurrentIndex(dlg._tilt_axis.findData("ring"))
    dlg._angles.setValue(12)
    dlg._iters.setValue(2)
    return dlg, pool, made


def _table(qtbot, dlg):
    win = dlg._fit_table_win
    qtbot.addWidget(win)
    return win


@pytest.mark.parametrize("ring, verdict, expected", [
    (True, True, [True, False]),          # hand-accept a particle the NPC check rejects
    (False, False, [False, True]),        # hand-reject a particle the run accepts
])
def test_a_repeated_re_run_keeps_the_whole_accepted_column(qtbot, monkeypatch, ring, verdict,
                                                           expected):
    dlg, _pool, made = _image_dialog(qtbot, monkeypatch,
                                     [_blob_particle(9, "a"), _blob_particle(10, "b")], ring=ring)
    dlg._run()
    first = _table(qtbot, dlg)
    first._manual[0] = verdict
    first._apply_accepted()
    assert first.accepted_flags() == expected
    _rerun_button(first).click()
    second = _table(qtbot, dlg)
    assert second.accepted_flags() == expected
    _rerun_button(second).click()                      # unchanged table, run again
    third = _table(qtbot, dlg)
    assert third.accepted_flags() == expected
    pts, kw = made[-1]
    kept = [i for i, ok in enumerate(expected) if ok]
    assert pts.shape[0] == sum(dlg._particles[i].n_locs for i in kept)
    verdicts = kw["run_record"]["settings"]["table_verdicts"]
    assert verdicts["accepted"] == [i + 1 for i in kept]
    assert verdicts["from_run"] == second._provenance["run_id"]
    assert sorted(verdicts["kept_out"]) == [str(i + 1) for i, ok in enumerate(expected) if not ok]


def test_a_re_run_keeps_rejections_through_filters_and_changed_settings(qtbot, monkeypatch):
    """A filter rejection and an NPC-check rejection stay rejected on re-runs --
    also once the NPC preparation is switched off, which would accept both --
    and the result is exactly the average of the accepted particle alone."""
    from minflux_viewer.analysis import particle_average as pa
    from minflux_viewer.core.particle_set import ParticleData
    from tests.npc_synthetic import make_set

    by_size = {len(P): P for P, _t, _x in make_set(6, seed=8, occupancy=0.8)}
    p1, p2 = (by_size[n] for n in sorted(by_size)[-2:])  # two pores of different size
    parts = [_blob_particle(9, "blob")] + [
        ParticleData(points=P, tid=np.arange(len(P)), source="acq", roi_name=n)
        for P, n in ((p1, "p1"), (p2, "p2"))]
    dlg, _pool, made = _image_dialog(qtbot, monkeypatch, parts, ring=True)
    dlg._run()
    t1 = _table(qtbot, dlg)
    assert t1.accepted_flags() == [False, True, True]  # the blob fails the NPC check
    t1._filters["n_locs"] = (len(p1) - 0.5, len(p1) + 0.5)
    t1._refresh_filter_state()
    assert t1.accepted_flags() == [False, True, False]
    _rerun_button(t1).click()
    t2 = _table(qtbot, dlg)
    assert t2.accepted_flags() == [False, True, False]
    assert t2._rows[2]["qc"] == "rejected in the fit table"
    assert t2._rows[0]["qc"].startswith("kept out by the fit table: compact")
    dlg._tilt_correct.setChecked(False)                # generic: no NPC check any more
    _rerun_button(t2).click()
    t3 = _table(qtbot, dlg)
    assert t3.accepted_flags() == [False, True, False]
    assert t3._rows[0]["qc"] == t2._rows[0]["qc"]      # carried forward, not stacked
    assert t3._rows[2]["qc"] == "rejected in the fit table"
    pts, kw = made[-1]
    record = kw["run_record"]
    assert record["settings"]["correct_tilt"] is False
    assert record["settings"]["table_verdicts"]["accepted"] == [2]
    assert sorted(record["settings"]["table_verdicts"]["kept_out"]) == ["1", "3"]
    assert record["run_summary"]["accepted"] == 1
    # The learned reference and the pool are those of the accepted particle alone.
    s = record["settings"]
    alone = pa.average_template_free(
        [np.asarray(p1, float)], box_nm=s["box_nm"], pixel_nm=s["pixel_nm"],
        n_angles=s["n_angles"], sigma_nm=s["sigma_nm"], n_iter=s["n_iter"], tol=s["tol"],
        correct_tilt=s["correct_tilt"], tilt_axis=s["tilt_axis"], ring_options=s["ring_options"],
        max_shift_nm=s["max_shift_nm"], subpixel=s["subpixel"], n_workers=1)
    np.testing.assert_allclose(pts, alone["points"][:, :3], atol=1e-9)


@pytest.mark.parametrize("method", ["free", "template", "npc_free"])
def test_a_rejected_row_without_usable_points_stays_out_when_the_field_grows(qtbot, monkeypatch,
                                                                            method):
    """Usability depends on the settings: a particle with no point inside a
    150 nm box's field is inside a 300 nm box's. A re-run with the table's
    column must still keep it out, and say so in the record."""
    from minflux_viewer.core.particle_set import ParticleData
    from tests.npc_synthetic import make_npc

    pore = make_npc(seed=3, occupancy=0.9)[0]
    far = np.array([[200.0, 200.0, 0.0], [-200.0, 200.0, 0.0],
                    [200.0, -200.0, 0.0], [-200.0, -200.0, 0.0]])
    parts = [ParticleData(points=pore, tid=np.arange(len(pore)), source="acq", roi_name="pore"),
             ParticleData(points=far, tid=np.arange(4), source="acq", roi_name="far")]
    dlg, _pool, made = _image_dialog(qtbot, monkeypatch, parts, ring=False)
    dlg._method.setCurrentIndex(dlg._method.findData(method))
    dlg._box_size.setValue(150.0)
    dlg._run()
    before = _table(qtbot, dlg)
    assert before.accepted_flags() == [True, False]
    assert before._rows[1]["candidate_valid"] is False
    assert "alignment field" in before._rows[1]["qc"]
    dlg._box_size.setValue(300.0)                    # the far particle is inside this field
    _rerun_button(before).click()
    after = _table(qtbot, dlg)
    assert after.accepted_flags() == [True, False]
    assert after._rows[1]["qc"].startswith("kept out by the fit table: no usable points")
    pts, kw = made[-1]
    assert pts.shape[0] == len(pore)
    record = kw["run_record"]
    assert record["settings"]["box_nm"] == 300.0
    assert record["settings"]["table_verdicts"]["accepted"] == [1]
    assert "2" in record["settings"]["table_verdicts"]["kept_out"]


def test_an_old_table_acts_only_on_its_own_run(qtbot, monkeypatch):
    dlg, pool, made = _image_dialog(qtbot, monkeypatch,
                                    [_blob_particle(9, "A1"), _blob_particle(10, "A2")], ring=False)
    dlg._run()
    old = _table(qtbot, dlg)
    old._manual[0] = False
    old._apply_accepted()
    assert old.accepted_flags() == [False, True]
    # Another pool of the same length, run: the old table's rows are not its rows.
    dlg._particles = [_blob_particle(21, "B1"), _blob_particle(22, "B2")]
    dlg._run()
    current = _table(qtbot, dlg)
    assert current.accepted_flags() == [True, True]
    before = len(pool.started)
    _rerun_button(old).click()
    assert len(pool.started) == before and dlg._fit_table_win is current
    assert "particle list changed" in dlg._status.text()
    # The old table's rebuild re-pools its own run's particles, under its record.
    n_made = len(made)
    old._do_rebuild()
    pts, kw = made[-1]
    assert len(made) == n_made + 1
    assert kw["run_record"]["run_id"] == old._provenance["run_id"]
    assert kw["run_record"]["rebuild"]["accepted_particles"] == [2]
    assert pts.shape[0] == old._rows[1]["n_locs"]
    # Same pool, but an intervening run with another method: refused while the
    # method differs, applied once it is the table's method again.
    dlg._method.setCurrentIndex(dlg._method.findData("template"))
    dlg._run()
    _table(qtbot, dlg)
    started = len(pool.started)
    _rerun_button(current).click()
    assert len(pool.started) == started and "is from the 'free' method" in dlg._status.text()
    dlg._method.setCurrentIndex(dlg._method.findData("free"))
    _rerun_button(current).click()
    assert len(pool.started) == started + 1
    again = _table(qtbot, dlg)
    assert again.accepted_flags() == [True, True]
    assert made[-1][1]["run_record"]["settings"]["table_verdicts"]["from_run"] == \
        current._provenance["run_id"]


def test_the_run_record_tells_row_selections_and_calibrations_apart(qtbot, tmp_path):
    import json
    from types import SimpleNamespace

    from minflux_viewer.analysis import particle_average as pa
    from minflux_viewer.core import loader as L
    from minflux_viewer.core.app_state import AppState
    from minflux_viewer.core.particle_set import ParticleData
    from minflux_viewer.core.save import save_processed
    from minflux_viewer.ui.analysis.particle_average_dialog import (
        IMAGE_COLS,
        ParticleFitTableWindow,
        _run_sources,
    )
    from minflux_viewer.ui.controllers import roi_command_controller as controller

    pts = np.random.default_rng(0).normal(size=(20, 3))
    ident = {"fingerprint": "same raw data", "row_view": ["last", True], "n_rows": 40}
    meta = {"source_identity": ident, "rezero_offset": [0, 0, 0], "z_scaling_factor": 1.0,
            "z_scale": 1.0}
    p = ParticleData(points=pts, source="source", roi_name="ROI 1", source_row=np.arange(20),
                     meta=dict(meta))
    q = ParticleData(points=pts * [1, 1, 0.7], source="source", roi_name="ROI 1",
                     source_row=np.arange(20, 40), meta={**meta, "z_scaling_factor": 0.7})
    tf = np.eye(4)
    tf[0, 3] = 12.5
    t = ParticleData(points=pts, source="source", roi_name="ROI 1", source_row=np.arange(20),
                     meta={**meta, "transform_4x4": tf})
    legacy = ParticleData(points=pts, source="old set", roi_name="ROI 1")
    src = pa.json_ready(_run_sources([p, q, t, legacy]))
    a, b, c, d = src
    assert a["observations"]["available"] and a["observations"]["n"] == 20
    assert (a["observations"]["min"], a["observations"]["max"]) == (0, 19)
    assert (b["observations"]["min"], b["observations"]["max"]) == (20, 39)
    assert a["observations"]["sha256"] != b["observations"]["sha256"]
    assert a["observations"]["sha256"] == c["observations"]["sha256"]     # same rows ...
    assert a["transform_4x4"] is None and c["transform_4x4"][0][3] == 12.5  # ... other recipe
    assert (a["z_scaling_factor"], b["z_scaling_factor"]) == (1.0, 0.7)
    assert a["points_sha256"] != b["points_sha256"]
    assert d["observations"]["available"] is False and "no source rows" in d["observations"]["reason"]
    assert d["source_identity"] is None and d["z_scaling_factor"] is None
    record = pa.run_provenance("free", {"box_nm": 150.0}, _run_sources([p, q, t, legacy]))
    assert record["particles"] == src
    # The CSV sidecar ...
    win = ParticleFitTableWindow([dict(particle=i + 1, n_locs=20, accepted=True)
                                  for i in range(4)], columns=IMAGE_COLS, provenance=record)
    qtbot.addWidget(win)
    win.write_csv(str(tmp_path / "table.csv"))
    side = json.loads((tmp_path / "table.csv.run.json").read_text(encoding="utf-8"))
    assert side["particles"] == src
    # ... and the result dataset, through a Zarr save and load.
    host = SimpleNamespace(_state=AppState(), _show_render=lambda idx: None)
    idx = controller.add_particle_average_dataset(
        host, np.random.default_rng(1).normal(0, 30, (60, 3)), name="avg", run_record=record)
    written = save_processed(host._state.datasets[idx], data_path=tmp_path / "avg", fmt="zarr",
                             content="raw", include={"recipe": True, "derived": True})
    back = L.load_zarr(written[0]).metadata["particle_average_run"]
    assert back["particles"] == src and back["method"] == "free"


def test_the_main_run_keeps_its_task_until_the_queued_finished_signal(qtbot, monkeypatch):
    """A real worker thread with queued delivery: the result arrives before the
    task's own finished signal. The dialog must still own the runnable then -- a
    task collected at that point broke its finished callback -- and release it
    once finished has arrived."""
    import gc
    from types import SimpleNamespace

    from minflux_viewer.core.app_state import AppState
    from minflux_viewer.core.particle_set import ParticleData
    from minflux_viewer.ui.analysis.particle_average_dialog import ParticleAverageWindow
    from tests.npc_synthetic import make_set

    made: dict = {}
    retained: list = []
    owner = SimpleNamespace(add_particle_average_dataset=lambda p, **kw: made.update(points=p, **kw))
    dlg = ParticleAverageWindow(AppState(), owner=owner)
    qtbot.addWidget(dlg)
    _budget(monkeypatch, 64 * 1024**3)
    dlg._particles = [ParticleData(points=p, tid=t, source="synthetic")
                      for p, t, _x in make_set(4, seed=42)]
    dlg._channels_by_particle = [{} for _ in dlg._particles]
    dlg._angles.setValue(12)
    monkeypatch.setattr(dlg, "_show_fit_table", lambda *a, **kw: None)
    real = dlg._on_done

    def delivered(*args):
        real(*args)
        retained.append(dlg._task is not None)
        gc.collect()                                   # what freed the task before the fix

    monkeypatch.setattr(dlg, "_on_done", delivered)
    dlg._run()
    qtbot.waitUntil(lambda: bool(made), timeout=15000)
    qtbot.waitUntil(lambda: dlg._task is None, timeout=5000)
    qtbot.wait(50)                                     # the deferred disconnect runs
    assert made["points"].shape[0] > 0
    assert retained == [True]                          # owned while finished was still queued


def test_sub_pixel_refinement_is_on_by_default_for_the_template_only(qtbot, monkeypatch):
    """D16: the option follows the method -- on for the template, off for the
    learned methods -- until set by hand; the run record says which was used."""
    from minflux_viewer.analysis import particle_average as pa
    from minflux_viewer.core.particle_set import ParticleData
    from tests.npc_synthetic import make_set

    parts = [ParticleData(points=P, tid=t, source="acq", roi_name=f"p{i}")
             for i, (P, t, _x) in enumerate(make_set(4, seed=8, occupancy=0.8))]
    dlg, _pool, made = _image_dialog(qtbot, monkeypatch, parts, ring=False)
    assert not dlg._subpixel.isChecked()                        # template-free: off
    for method, on in (("npc_free", False), ("template", True), ("free", False)):
        dlg._method.setCurrentIndex(dlg._method.findData(method))
        assert dlg._subpixel.isChecked() is on, method
    dlg._method.setCurrentIndex(dlg._method.findData("template"))
    dlg._tilt_correct.setChecked(False)
    calls = []
    real = pa.average_particles

    def spy(*a, **kw):
        calls.append(kw.get("subpixel"))
        return real(*a, **kw)

    monkeypatch.setattr(pa, "average_particles", spy)
    dlg._run()
    _table(qtbot, dlg)
    assert calls == [True] and made[-1][1]["run_record"]["settings"]["subpixel"] is True
    assert made[-1][1]["run_record"]["algorithm_revision"] == pa.ALGORITHM_REVISION["template"]
    dlg._subpixel.click()                                         # by hand: off, and kept
    dlg._method.setCurrentIndex(dlg._method.findData("free"))
    dlg._method.setCurrentIndex(dlg._method.findData("template"))
    assert not dlg._subpixel.isChecked()
    dlg._run()
    _table(qtbot, dlg)
    assert calls[-1] is False and made[-1][1]["run_record"]["settings"]["subpixel"] is False
