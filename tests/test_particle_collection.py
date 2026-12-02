"""Collection calibration, crop provenance and diagnostic-only crop-edge flags."""
import numpy as np
import pytest

from minflux_viewer.analysis import npc_geomfit as gf
from minflux_viewer.analysis import particle_average as pa
from minflux_viewer.analysis import particle_stats as ps
from minflux_viewer.core.particle_extract import extract_particles
from minflux_viewer.core.particle_set import load_particle_set, save_particle_set
from tests.npc_synthetic import make_npc
from tests.test_particle_set import _dataset_with_cluster, _rect


@pytest.mark.parametrize("content", ["all", "loc_tid"])
@pytest.mark.parametrize("source", ["default", "manual"])
def test_crop_and_calibration_provenance_survive_both_particle_set_modes(tmp_path, content, source):
    ds = _dataset_with_cluster()
    if source != "default":
        ds.set_z_scaling_factor(1.0, source=source)
    rec = _rect(400, 400, 100, 120)
    rec.geometry["angle"] = 17.0
    parts = extract_particles(ds, [rec])
    assert parts[0].meta["z_scaling_source"] == source
    assert parts[0].meta["source_num_dim"] == 3
    assert parts[0].meta["crop_box"] == {"width_nm": 100.0, "height_nm": 120.0, "angle_deg": 17.0}
    path = tmp_path / "particles.h5"
    save_particle_set(path, parts, content=content)
    loaded = load_particle_set(path)[0]
    for key in ("z_scaling_source", "source_num_dim", "crop_box"):
        assert loaded.meta[key] == parts[0].meta[key]
    assert loaded.meta["z_scaling_factor"] == 1.0


def test_legacy_crop_and_calibration_source_stay_unknown_even_after_resaving(tmp_path):
    import h5py

    parts = extract_particles(_dataset_with_cluster(), [_rect(400, 400, 100, 100)])
    path = tmp_path / "old.h5"
    save_particle_set(path, parts)
    with h5py.File(path, "a") as f:
        for key in ("z_scaling_source", "source_num_dim", "crop_box"):
            if key in f["particles"]:
                del f["particles"][key]
    loaded = load_particle_set(path)
    assert all(loaded[0].meta.get(key) is None for key in ("z_scaling_source", "source_num_dim", "crop_box"))
    save_particle_set(tmp_path / "resaved.h5", loaded)
    assert load_particle_set(tmp_path / "resaved.h5")[0].meta.get("crop_box") is None


def test_box_margin_uses_the_crop_axes_and_does_not_guess_missing_geometry():
    box = {"width_nm": 100.0, "height_nm": 150.0, "angle_deg": 0.0}
    assert ps.box_margin_nm([20, 0, 0], 40.0, box) == pytest.approx(-10.0)
    assert ps.box_margin_nm([20, 0, 0], 40.0, {**box, "angle_deg": 90.0}) == pytest.approx(10.0)
    assert np.isnan(ps.box_margin_nm([0, 0, 0], 40.0, None))
    assert np.isnan(ps.box_margin_nm(None, 40.0, box))


@pytest.mark.parametrize("method", ["template", "free", "npc_free", "geomfit"])
@pytest.mark.parametrize("width,edge", [(100.0, True), (150.0, False)])
def test_every_method_flags_a_ring_at_its_original_crop_edge_without_changing_the_average(method, width, edge):
    points, tid, _truth = make_npc(seed=17, diameter=107.0, phase=np.pi / 8,
        occupancy=1.0, linkage=1.0, jitter_xy=1.0, jitter_z=2.0)
    mask = np.max(np.abs(points[:, :2]), axis=1) <= width / 2
    p = pa.collapse_traces(points[mask], tid[mask])
    box = {"width_nm": width, "height_nm": width, "angle_deg": 0.0}

    def average(crops):
        if method == "geomfit":
            return gf.average_npc_geomfit([p], subunit_init=False, uncertainty=False,
                                          crop_boxes=crops)
        kw = dict(box_nm=150.0, pixel_nm=3.0, n_angles=12, n_workers=1,
                  correct_tilt=True, tilt_axis="ring", crop_boxes=crops)
        if method == "template":
            template = pa.geometry_template_image("npc", {"diameter_nm": 100.0}, 150.0, 3.0)
            return pa.average_template_provided([p], template, rotation_period_deg=45.0, **kw)
        return pa.average_template_free([p], n_iter=2, reference_symmetry=8 if method == "npc_free" else None,
                                        **kw)

    result, unflagged = average([box]), average(None)
    row = result["table"][0]
    assert bool(row["box_edge"]) is edge
    assert (row["box_margin_nm"] < ps.QC_BOX_MARGIN_NM) == edge
    assert ("ring reaches the box edge" in row.get("flags", "")) == edge
    assert row["accepted"] == unflagged["table"][0]["accepted"]
    np.testing.assert_array_equal(result["points"], unflagged["points"])
    if "template" in result:
        np.testing.assert_array_equal(result["template"], unflagged["template"])


def test_collection_summary_counts_only_known_unset_3d_sources_and_edge_flags():
    rows = [dict(accepted=True, source_num_dim=dim, z_scaling_source=source, box_edge=edge)
            for dim, source, edge in [(3, "default", "yes"), (3, "manual", ""),
                                      (2, "default", ""), (None, None, "")]]
    summary = ps.run_summary(rows)
    assert summary["counts"]["z_scaling_unset"] == 1
    assert summary["counts"]["at_box_edge"] == 1
    assert "axial sizes apparent" in summary["text"]
