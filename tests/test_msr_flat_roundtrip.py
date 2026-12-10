"""Flat acquisition exports preserve legacy status values and bead context."""
from __future__ import annotations

import json

import numpy as np
import pytest

from minflux_viewer.core.loader_format_readers import load_csv
from minflux_viewer.core.save import write_raw_array


@pytest.mark.parametrize("delimiter", [",", ";"])
def test_legacy_status_words_do_not_turn_into_m2410_nonfinal_codes(tmp_path, delimiter):
    raw = np.zeros(8, dtype=[("itr", "i4"), ("loc", "f8", (3,)), ("vld", "?"),
                             ("sta", "i4"), ("sqi", "u4"), ("thi", "u4"), ("tid", "i8")])
    raw["itr"] = np.tile([0, 1], 4)
    raw["sta"] = [-1, 4098, 4096, 4096, 0, 4098, 4096, 4098]
    raw["loc"] = np.arange(24).reshape(8, 3) * 1e-9
    raw["vld"] = np.repeat([True, True, False, True], 2)
    raw["sqi"] = 70000
    raw["thi"] = 513
    raw["tid"] = np.repeat(np.arange(4), 2)
    path = write_raw_array(tmp_path / "legacy_mfx", "csv", raw)
    if delimiter != ",":
        path.write_text(path.read_text().replace(",", delimiter))
    ds = load_csv(path, prefs={"attributes": {"computed": []}}, apply_sidecar=False)
    assert ds.prop.num_loc == 3
    assert ds.metadata["valid_num_loc"] == 3
    np.testing.assert_array_equal(ds.mfx_raw["sta"], raw["sta"])
    np.testing.assert_array_equal(ds.mfx_raw["sqi"], raw["sqi"])
    np.testing.assert_array_equal(ds.mfx_raw["thi"], raw["thi"])


def test_documented_modern_status_remains_authoritative(tmp_path):
    raw = np.zeros(2, dtype=[("itr", "i4"), ("loc", "f8", (3,)), ("vld", "?"), ("sta", "i4")])
    raw["vld"] = True
    raw["itr"] = [0, 1]
    raw["sta"] = [1, 2]
    path = write_raw_array(tmp_path / "modern_mfx", "csv", raw)
    ds = load_csv(path, prefs={"attributes": {"computed": []}}, apply_sidecar=False)
    assert ds.prop.num_loc == 1
    assert ds.attr["sta"].tolist() == [1]


@pytest.mark.parametrize("fmt", ["mat", "npy", "json", "csv"])
def test_bead_companions_restore_recorded_names_used_beads_and_roi(tmp_path, fmt):
    from minflux_viewer.core.mbm_file import read_mbm_companion
    from minflux_viewer.core.msr_export_metadata import payload
    from minflux_viewer.plugins.msr_reader.beads_drift import extract_bead_drift
    from tests.test_mbm_companion import _bead_points

    points = _bead_points()
    path = write_raw_array(tmp_path / "run_mbm", fmt, points, root="mbm")
    names = {str(gri): {"gri": gri, "name": name} for gri, name in [(101, "R113"), (102, "R200"), (103, "R5")]}
    source = dict(source="original.msr", dataset_key="obf:18", did="run-id")
    (tmp_path / "run_mbm_metadata.json").write_text(json.dumps(payload(
        "mbm_metadata", {"points_by_gri": names, "used": ["R113", "R5"]}, **source)))
    roi = {"corners": [[0, 0], [1e-5, 2e-5]], "linked_dta": "run-id"}
    other = {**roi, "linked_dta": "another-run"}
    (tmp_path / "run_metadata.json").write_text(json.dumps(payload(
        "source_metadata", {"": {"rois": [roi, other]}}, **source)))
    got, metadata = read_mbm_companion(path)
    np.testing.assert_array_equal(got, points)
    beads = extract_bead_drift(got, metadata["points_by_gri"], metadata["used"])
    assert [bead["rid"] for bead in beads] == ["R113", "R5"]
    assert [bead["gri"] for bead in beads] == [101, 103]
    assert len(metadata["acquisition_rois"]) == 1
    assert metadata["acquisition_rois"][0].did == "run-id"


@pytest.mark.parametrize("problem", ["schema", "bead_ids", "identity", "malformed"])
def test_incompatible_bead_metadata_is_reported(tmp_path, problem):
    from minflux_viewer.core.mbm_file import read_mbm_companion
    from minflux_viewer.core.msr_export_metadata import MARKER, payload
    from tests.test_mbm_companion import _bead_points

    path = write_raw_array(tmp_path / "run_mbm", "npy", _bead_points(), root="mbm")
    document = payload("mbm_metadata", {
        "points_by_gri": {str(g): {"gri": g, "name": str(g)} for g in (101, 102, 103)}, "used": []}, did="one")
    if problem == "schema":
        document[MARKER]["schema"] = 999
    elif problem == "bead_ids":
        document["content"]["points_by_gri"].pop("103")
    elif problem == "identity":
        (tmp_path / "run_metadata.json").write_text(json.dumps(payload("source_metadata", {}, did="another")))
    metadata_path = tmp_path / "run_mbm_metadata.json"
    metadata_path.write_text("bad JSON" if problem == "malformed" else json.dumps(document))
    with pytest.raises(ValueError):
        read_mbm_companion(path)


def test_bare_and_unmarked_companions_keep_numeric_bead_ids(tmp_path):
    from minflux_viewer.core.mbm_file import read_mbm_companion
    from tests.test_mbm_companion import _bead_points

    path = write_raw_array(tmp_path / "run_mbm", "npy", _bead_points(), root="mbm")
    assert read_mbm_companion(path)[1] == {}
    (tmp_path / "run_mbm_metadata.json").write_text('{"used":["unmarked, do not apply"]}')
    assert read_mbm_companion(path)[1] == {}


@pytest.mark.parametrize("fmt", ["mat", "npy", "json", "csv"])
@pytest.mark.parametrize("marked", [False, True])
def test_gui_companion_route_uses_marked_metadata(tmp_path, qtbot, fmt, marked, monkeypatch):
    from PyQt6.QtWidgets import QMessageBox

    from minflux_viewer.core.msr_export_metadata import payload
    from tests.test_mbm_companion import _bead_points
    from tests.test_msr_open_routes import _state, _window

    path = write_raw_array(tmp_path / "run_mbm", fmt, _bead_points(), root="mbm")
    if marked:
        (tmp_path / "run_mbm_metadata.json").write_text(json.dumps(payload("mbm_metadata", {
            "points_by_gri": {str(g): {"gri": g, "name": f"R{g}"} for g in (101, 102, 103)}, "used": ["R102"]})))
    errors = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *_args: errors.append(_args[-1]))
    window = _window(qtbot, _state())
    window._route_file(str(path))
    qtbot.waitUntil(lambda: bool(errors or getattr(window, "_modeless_windows", [])), timeout=30000)
    assert not errors
    info = window._modeless_windows[-1]
    assert [bead["rid"] for bead in info._beads] == (["R102"] if marked else ["101", "102", "103"])
    info.close()
    window.close()
