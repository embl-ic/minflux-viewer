"""Software provenance must not change measurement or shared-recipe contracts."""

import json
from datetime import datetime

import numpy as np
import pytest
from scipy.io import loadmat, savemat

import minflux_viewer
from minflux_viewer.core import loader as L
from minflux_viewer.core import minflux_zarr as mz
from minflux_viewer.core.minflux_zarr import (
    APP_VERSION_ATTR,
    CREATED_ATTR,
    FORMAT_ATTR,
    FORMAT_ID,
    PROJECT_FORMAT_ID,
    write_minflux_zarr,
    write_minflux_zarr_project,
)
from minflux_viewer.core.save import metadata_sidecar_path, write_raw_array
from minflux_viewer.msr.export import export_arrays
from tests.test_minflux_zarr import _dataset
from tests.test_msr_entry_identity import _mfx
from tests.test_msr_export import _mbm

# Frozen schema-1.x fingerprint exclusions in v0.4.5 and 58897f9. Using the
# current writer's set here would hide new attributes that older readers hash.
_LEGACY_ZARR_RESERVED_ATTRS = {
    "_minflux_viewer_format", "_minflux_viewer_schema_version",
    "_minflux_viewer_created", "_minflux_viewer_app_version",
    "_minflux_viewer_component", "_minflux_viewer_layout",
    "_minflux_viewer_roles", "_minflux_viewer_field_metadata",
    "_minflux_viewer_payload", "_minflux_viewer_raw_sha256",
}


def _write_zarr(tmp_path, project):
    ds = _dataset(tmp_path)
    if project:
        second = _dataset(tmp_path)
        second.metadata["native_zarr_mfx_attrs"]["did"] = "did-second"
        return write_minflux_zarr_project([ds, second], tmp_path / "project.zarr")
    return write_minflux_zarr(ds, tmp_path / "dataset.zarr")


def _update_zarr(path, project):
    members = mz.load_minflux_zarr_project(path).datasets
    for member in members:
        member.set_z_scaling_factor(0.81, source="compatibility test")
    if project:
        mz.update_minflux_zarr_project_viewer(members, path)
    else:
        mz.update_minflux_zarr_viewer(members[0], path)


@pytest.mark.parametrize("project", [False, True])
def test_new_zarr_can_be_updated_using_the_legacy_fingerprint_contract(tmp_path, monkeypatch, project):
    import zarr

    path = _write_zarr(tmp_path, project)
    with monkeypatch.context() as legacy:
        legacy.setattr(mz, "_RESERVED_ATTRS", _LEGACY_ZARR_RESERVED_ATTRS)
        _update_zarr(path, project)
    assert mz.load_minflux_zarr_project(path).datasets[0].cali.z_scaling_factor == 0.81
    root = zarr.open_group(str(path), mode="r")
    nodes = [root, *root["datasets"].values()] if project else [root]
    for node in nodes:
        assert {key for key in node.attrs if key.startswith("_minflux_viewer_")} <= (
            _LEGACY_ZARR_RESERVED_ATTRS
        )


@pytest.mark.parametrize("project", [False, True])
def test_zarr_resaved_using_legacy_rules_can_be_updated_by_current_reader(tmp_path, monkeypatch, project):
    path = _write_zarr(tmp_path, project)
    resaved = tmp_path / "resaved.zarr"
    with monkeypatch.context() as legacy:
        legacy.setattr(mz, "_RESERVED_ATTRS", _LEGACY_ZARR_RESERVED_ATTRS)
        members = mz.load_minflux_zarr_project(path).datasets
        if project:
            write_minflux_zarr_project(members, resaved)
        else:
            write_minflux_zarr(members[0], resaved)
    _update_zarr(resaved, project)
    assert mz.load_minflux_zarr_project(resaved).datasets[0].cali.z_scaling_factor == 0.81


def test_flat_exports_share_software_provenance_without_changing_layouts(tmp_path):
    formats = ["mat", "npy", "json", "csv"]
    before = datetime.now().astimezone().replace(microsecond=0)
    export_arrays(str(tmp_path), "run", formats, _mfx(60, seed=2), None)
    after = datetime.now().astimezone()
    sides = list(tmp_path.glob("*_viewer_metadata.json"))
    assert sides == [metadata_sidecar_path(tmp_path / "run_mfx.npy")]
    metadata = json.loads(sides[0].read_text(encoding="utf-8"))
    producer = metadata["generated_by"]
    assert producer["name"] == "minflux-viewer"
    assert producer["version"] == minflux_viewer.__version__
    created = datetime.fromisoformat(producer["created"])
    assert created.utcoffset() is not None
    assert before <= created <= after
    assert next(iter(metadata)) == "minflux_viewer_metadata"
    assert metadata["data_stem"] == "run_mfx"
    for extension in formats:
        assert metadata_sidecar_path(tmp_path / f"run_mfx.{extension}") == sides[0]
    assert isinstance(json.loads((tmp_path / "run_mfx.json").read_text()), list)
    assert (tmp_path / "run_mfx.csv").read_text().splitlines()[0].startswith("vld,")
    assert np.load(tmp_path / "run_mfx.npy", allow_pickle=False).dtype.names


@pytest.mark.parametrize("producer_state", ["absent", "undated", "dated"])
def test_new_format_can_reuse_recipe_from_an_older_application(tmp_path, monkeypatch, producer_state):
    raw = _mfx(60, seed=2)
    export_arrays(str(tmp_path), "run", ["npy"], raw, None)
    side = metadata_sidecar_path(tmp_path / "run_mfx.npy")
    metadata = json.loads(side.read_text(encoding="utf-8"))
    if producer_state == "absent":
        metadata.pop("generated_by")
    else:
        metadata["generated_by"]["version"] = "0.1.0"
        if producer_state == "undated":
            metadata["generated_by"].pop("created")
        else:
            metadata["generated_by"]["created"] = "2000-01-01T00:00:00+00:00"
    side.write_text(json.dumps(metadata), encoding="utf-8")
    before = side.read_bytes()
    monkeypatch.setattr(minflux_viewer, "__version__", "0.5.0-test")
    export_arrays(str(tmp_path), "run", ["mat"], raw, None, preserve_recipe=True)
    assert side.read_bytes() == before
    assert "minflux-viewer 0.5.0-test" in loadmat(tmp_path / "run_mfx.mat")["__header__"].decode()

    # Producer differences are harmless; an actual processing change is not.
    metadata["calibration"]["z_scaling_factor"] = 0.75
    side.write_text(json.dumps(metadata), encoding="utf-8")
    incompatible = side.read_bytes()
    with pytest.raises(FileExistsError):
        export_arrays(str(tmp_path), "run", ["json"], raw, None, preserve_recipe=True)
    assert side.read_bytes() == incompatible
    assert not (tmp_path / "run_mfx.json").exists()


def test_rewriting_shared_recipe_refreshes_its_producer_date(tmp_path):
    raw = _mfx(60, seed=2)
    export_arrays(str(tmp_path), "run", ["npy"], raw, None)
    side = metadata_sidecar_path(tmp_path / "run_mfx.npy")
    metadata = json.loads(side.read_text(encoding="utf-8"))
    metadata["generated_by"] = {
        "name": "minflux-viewer", "version": "0.1.0", "created": "2000-01-01T00:00:00+00:00",
    }
    side.write_text(json.dumps(metadata), encoding="utf-8")
    export_arrays(str(tmp_path), "run", ["json"], raw, None)
    producer = json.loads(side.read_text(encoding="utf-8"))["generated_by"]
    assert producer["version"] == minflux_viewer.__version__
    assert datetime.fromisoformat(producer["created"]) > datetime.fromisoformat("2000-01-01T00:00:00+00:00")


@pytest.mark.parametrize("root", ["mfx", "mbm"])
def test_mat_identifier_changes_only_descriptive_header_and_remains_readable(tmp_path, root):
    raw = _mfx(60, seed=2) if root == "mfx" else _mbm()
    reference = tmp_path / "reference.mat"
    savemat(reference, {root: {name: raw[name] for name in raw.dtype.names}},
            do_compression=True, long_field_names=True)
    output = write_raw_array(tmp_path / "identified.mat", "mat", raw, root=root)
    assert output.read_bytes()[116:] == reference.read_bytes()[116:]
    payload = loadmat(output)
    assert {key for key in payload if not key.startswith("__")} == {root}
    header = payload["__header__"].decode("ascii")
    assert header.startswith("MATLAB 5.0 MAT-file, Generated by: minflux-viewer ")
    assert minflux_viewer.__version__ in header
    assert datetime.fromisoformat(header.split("Created on: ")[1]).utcoffset() is not None
    if root == "mfx":
        loaded = L.load_dataset(output, apply_sidecar=False)
        np.testing.assert_array_equal(loaded.mfx_raw["itr"], raw["itr"])


@pytest.mark.parametrize("project", [False, True])
def test_zarr_has_application_version_creation_and_native_acquisition_dates(tmp_path, project):
    import zarr

    ds = _dataset(tmp_path)
    if project:
        second = _dataset(tmp_path)
        second.metadata["native_zarr_mfx_attrs"]["did"] = "did-second"
        path = write_minflux_zarr_project([ds, second], tmp_path / "project.zarr")
    else:
        path = write_minflux_zarr(ds, tmp_path / "dataset.zarr")
    root = zarr.open_group(str(path), mode="r")
    nodes = [root, root["datasets/d000000"], root["datasets/d000001"]] if project else [root]
    for node in nodes:
        assert node.attrs[FORMAT_ATTR] == (PROJECT_FORMAT_ID if project and node is root else FORMAT_ID)
        assert node.attrs[APP_VERSION_ATTR] == minflux_viewer.__version__
        assert datetime.fromisoformat(node.attrs[CREATED_ATTR]).utcoffset() is not None
    dataset_root = root["datasets/d000000"] if project else root
    assert dataset_root["mfx"].attrs["acquisition_date"] == (
        ds.metadata["native_zarr_mfx_attrs"]["acquisition_date"]
    )
    loaded = L.load_zarr(path / "datasets/d000000" if project else path)
    assert loaded.metadata["native_zarr_root_attrs"] == ds.metadata["native_zarr_root_attrs"]
