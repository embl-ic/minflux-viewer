"""Known-truth metrics: geometry, missing support and rigid-pose invariance."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from minflux_viewer.core import simulate


@pytest.fixture
def pv():
    from minflux_viewer.analysis import particle_validation

    return particle_validation


def _sites():
    p = {**simulate.default_params("npc"), "n_pores": 1, "size_nm": 0.0}
    layout = simulate.npc_layout(p, np.random.default_rng(1))
    return layout.sites[0] - layout.centres[0]


def test_site_centroid_error_removes_only_one_rigid_pose(pv):
    sites = _sites()
    p = np.repeat(sites, 10, axis=0)
    rng = np.random.default_rng(2)
    noise = rng.normal(0, 1, p.shape).reshape(16, 10, 3)
    noise -= noise.mean(axis=1, keepdims=True)
    p += noise.reshape(-1, 3)
    r = Rotation.from_euler("xyz", [31, -62, 17], degrees=True).as_matrix()
    out = pv.site_error(p @ r.T + [80, -47, 92], sites)
    assert out["available"] and out["rms_nm"] < 1e-10
    assert out["n_occupied"] == 16 and out["max_sector_share"] == pytest.approx(0.125)
    np.testing.assert_array_equal(out["occupancy"], np.full(16, 10))
    # A global dilation cannot be absorbed by a rigid alignment.
    larger = pv.site_error(p * 1.2, sites)
    assert larger["rms_nm"] > 10


def test_missing_sites_are_not_imputed_and_the_hot_sector_is_reported(pv):
    sites = _sites()
    out = pv.site_error(np.repeat(sites[[0, 1, 2, 8, 9, 10]], [40, 10, 10, 40, 10, 10], axis=0), sites)
    assert out["n_occupied"] == 6 and np.isnan(out["centroids"]).any()
    assert sorted(out["occupancy"].tolist()) == [0] * 10 + [10] * 4 + [40] * 2
    assert out["max_sector_share"] == pytest.approx(2 / 3)
    assert not pv.site_error(np.empty((0, 3)), sites)["available"]


def test_transform_errors_use_the_same_common_pose_and_symmetry(pv):
    r = Rotation.from_euler("xyz", [19, -28, 42], degrees=True).as_matrix()
    c = np.array([10.0, -9.0, 4.0])
    truth = np.eye(4)
    truth[:3, :3], truth[:3, 3] = r.T, -r.T @ c
    common = np.eye(4)
    common[:3, :3] = Rotation.from_euler("z", 23, degrees=True).as_matrix()
    common[:3, 3] = [5, 3, -7]
    errors = pv.transform_errors([common @ truth, None], [c, c], [r[:, 2]] * 2,
                                [r[:, 0]] * 2, reference_transform=np.linalg.inv(common))
    assert errors[0]["available"] and not errors[1]["available"]
    assert errors[0]["centre_nm"] < 1e-12
    assert errors[0]["phase_deg"] < 1e-12 and errors[0]["tilt_deg"] < 1e-5
    bad = truth.copy()
    spin = Rotation.from_euler("z", 52, degrees=True).as_matrix()
    bad[:3, :3], bad[:3, 3] = spin @ r.T, -spin @ r.T @ c + [3, 4, 0]
    e = pv.transform_errors([bad], [c], [r[:, 2]], [r[:, 0]])[0]
    assert e["centre_nm"] == pytest.approx(5)
    assert e["phase_deg"] == pytest.approx(7)
    bad[:3, :3] *= 2
    with pytest.raises(ValueError, match="rigid"):
        pv.transform_errors([bad], [c], [r[:, 2]], [r[:, 0]])


def test_invalid_truth_is_refused(pv):
    with pytest.raises(ValueError, match="finite"):
        pv.site_error([[np.nan, 0, 0]], _sites())
    with pytest.raises(ValueError, match="two rings"):
        pv.site_error(_sites(), np.zeros((8, 3)))


@pytest.mark.parametrize("tilt", [0.0, 25.0])
@pytest.mark.parametrize("method", ["template", "npc_free", "geomfit"])
def test_npc_methods_recover_the_simulators_known_sites_and_poses(pv, method, tilt):
    from tests.npc_simulator_truth import average, make_set

    truth = make_set(n=8, molecules=60, background=0.05, tilt_max=tilt)
    result = average(truth, method)
    assert result["n_accepted"] == 8
    metric = pv.site_error(result["points"], truth["sites"])
    assert metric["available"] and metric["n_occupied"] == 16
    # Fixed from the pre-refinement protocol: measured 1.56–1.87 nm site RMS,
    # <=1.43 nm centre, <=1.09° phase, <=1.28° tilt; bounds leave numerical margin.
    assert metric["rms_nm"] < 3.5
    errors = pv.transform_errors(result["particle_transforms"], truth["centres"], truth["axes"],
                                 truth["frame_u"], reference_transform=metric["transform"])
    for key, limit in (("centre_nm", 3.0), ("phase_deg", 2.5), ("tilt_deg", 3.0)):
        assert np.sqrt(np.mean([e[key] ** 2 for e in errors])) < limit


def test_generic_reference_averaging_fails_the_sector_criterion_on_sparse_simulator_pores(pv):
    from tests.npc_simulator_truth import average, make_set

    truth = make_set(n=32, molecules=24, background=0.0, tilt_max=0.0)
    generic = pv.site_error(average(truth, "free")["points"], truth["sites"])
    assisted = pv.site_error(average(truth, "npc_free")["points"], truth["sites"])
    # Both can have a small site error while the generic method collects bright
    # corners into one sector (measured 0.225 vs 0.137; balanced = 0.125).
    assert generic["rms_nm"] < 3.5 and assisted["rms_nm"] < 3.5
    assert generic["max_sector_share"] > 0.18 > assisted["max_sector_share"]
