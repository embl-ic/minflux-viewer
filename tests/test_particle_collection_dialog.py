"""Collection warnings and crop diagnostics through the particle-average UI."""
import numpy as np
import pytest

from minflux_viewer.core.app_state import AppState
from minflux_viewer.core.particle_set import ParticleData
from minflux_viewer.ui.analysis import particle_average_dialog as dialog
from tests.npc_synthetic import make_npc
from tests.test_particle_average_dialog import (
    _dataset_with_cluster,
    _detection_box,
    _image_dialog,
    _table,
)


def test_recipe_snapshots_copy_arrays_without_reinterpreting_unknown_values(qapp):
    particle = ParticleData(points=np.zeros((5, 3)), meta={
        "z_scale": float("nan"), "z_scaling_factor": 1.0, "transform_4x4": np.eye(4)})
    overlap = dialog._overlap_snapshot([particle])[0]
    source = dialog._run_sources([particle])[0]
    particle.meta["transform_4x4"][0, 0] = 2.0
    assert np.isnan(overlap.meta["z_scale"]) and np.isnan(source["z_scale"])
    np.testing.assert_array_equal(overlap.meta["transform_4x4"], np.eye(4))
    np.testing.assert_array_equal(source["transform_4x4"], np.eye(4))


@pytest.mark.parametrize("source,dim,warns", [("default", 3, True), ("manual", 3, False),
                                           ("default", 2, False)])
@pytest.mark.parametrize("pair", [False, True])
def test_collection_warns_only_for_a_known_unset_3d_factor(qtbot, monkeypatch, source, dim, warns, pair):
    state = AppState()
    messages = []
    monkeypatch.setattr(state, "log", lambda text, *args: messages.append(text))
    ds = _dataset_with_cluster()
    ds.prop.num_dim = dim
    if source != "default":
        ds.set_z_scaling_factor(1.0, source=source)
    state.add_dataset(ds)
    state.set_active(0)
    rec = _detection_box(from_dataset_idx=0)
    state.rois.add(rec)
    win = dialog.ParticleAverageWindow(state)
    qtbot.addWidget(win)
    if pair:
        monkeypatch.setattr(dialog.ParticleLoadDialog, "get_spec", lambda self: {
            "mode": "pair", "data_path": "acquisition.npy", "roi_path": "boxes.json"})
        monkeypatch.setattr(win, "_load_pair_dataset", lambda path: ds)
        monkeypatch.setattr(dialog, "records_from_roi_json", lambda path: [rec])
        win._load_particles()
    else:
        win._collect()
    assert len(win._particles) == 1
    phrase = "Z scaling factor 1.0, never set: axial sizes are apparent."
    assert (phrase in win._status.text()) is warns
    assert any(phrase in text for text in messages) is warns
    if not pair:
        ds.filter_mask = np.zeros(len(ds.loc_nm), dtype=bool)
        win._collect()
        assert "never set" not in win._status.text()  # no new crop: no warning for the old pool


@pytest.mark.parametrize("method", ["free", "template", "npc_free", "geomfit"])
def test_run_records_collection_geometry_and_shows_edge_flags_in_every_method(qtbot, monkeypatch, method):
    from copy import deepcopy

    points, tid, _ = make_npc(seed=3, diameter=107, occupancy=1.0, phase=np.pi / 8)
    meta = {"z_scaling_source": "default", "z_scaling_factor": 1.0, "source_num_dim": 3,
            "crop_box": {"width_nm": 100.0, "height_nm": 100.0, "angle_deg": 0.0},
            "rezero_offset": [0.0, 0.0, 0.0], "transform_4x4": np.eye(4),
            "source_identity": {"fingerprint": "a" * 64, "fingerprint_kind": "raw-store-sha256-v1",
                                "row_view": ["last", True], "n_rows": len(points)}}
    particle = ParticleData(points=points, tid=tid, meta=meta, source_row=np.arange(len(points)))
    duplicate = ParticleData(points=points.copy(), tid=tid.copy(), meta=deepcopy(meta),
                             source_row=np.arange(len(points)))
    expected_crop = dict(meta["crop_box"])
    win, pool, made = _image_dialog(qtbot, monkeypatch, [particle, duplicate], ring=True)
    # Change the live metadata after submission captured its inputs, before the
    # worker starts: the record must keep the geometry actually sent to fitting.
    def mutate_live_recipe(task):
        particle.meta["crop_box"].update(width_nm=200.0, height_nm=200.0)
        particle.meta["rezero_offset"][0] = 900.0
        particle.meta["transform_4x4"][0, 0] = 2.0

    pool._before = mutate_live_recipe
    win._method.setCurrentIndex(win._method.findData(method))
    win._run()
    table = _table(qtbot, win)
    assert table.accepted_flags() == [True, False]
    row = table._rows[0]
    assert row["box_edge"] == "yes"
    assert row["box_margin_nm"] < 5.0
    assert "box_margin_nm" in [col[1] for col in table._columns]
    record = made[-1][1]["run_record"]
    assert record["particles"][0]["crop_box"] == expected_crop
    assert record["particles"][0]["rezero_offset"] == [0.0, 0.0, 0.0]
    np.testing.assert_array_equal(record["particles"][0]["transform_4x4"], np.eye(4))
    assert record["particles"][0]["z_scaling_source"] == "default"
    assert record["overlap"]["counts"]["duplicate"] == 1
    assert record["run_summary"]["z_scaling_unset"] == 2
    assert record["run_summary"]["at_box_edge"] == 2
