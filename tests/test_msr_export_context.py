"""Raw exports carry portable acquisition facts and bound preparation memory."""
from __future__ import annotations

import json
import shutil
import weakref

import numpy as np
import pytest

from minflux_viewer.core.dataset_io import load_dataset
from minflux_viewer.core.save import (
    dataset_to_mfx_array,
    dataset_to_mfx_columns,
    flatten_mfx_array,
    metadata_sidecar_path,
    write_raw_array,
)
from minflux_viewer.msr.conversion import ConversionJob
from tests.test_msr_zarr_roundtrip_context import _modern_acquisition


def test_every_flat_format_restores_context_without_source_or_native_siblings(tmp_path):
    from minflux_viewer.msr.read import Acquisition
    from minflux_viewer.msr.writer import MsrChannel, write_minflux_msr
    from tests.test_msr_entry_identity import _beads, _mfx

    source = tmp_path / "one.msr"
    sequence = {"id": "recorded", "Itr": [{"Mode": {"id": "mflx", "pattern": "hexagon", "dim": 2},
                                         "patGeoFactor": 0.1}]}
    write_minflux_msr(source, [MsrChannel(
        mfx=_mfx(60, seed=2), name="run", beads=_beads([12, 15], seed=9),
        points_by_gri={"12": {"gri": 12, "name": "R113"}, "15": {"gri": 15, "name": "R200"}},
        used=["R113"], acquisition_date="2026-04-21T13:09:33+02:00",
        native_mfx_attrs={"measurement": {"threads": [{"sequences": [sequence]}]}})])
    with Acquisition(source) as acquisition:
        direct = acquisition.dataset(acquisition.entries[0]["key"])
    formats = ("npy", "mat", "json", "csv")
    report = ConversionJob().add_file(source).include("mfx", "mbm").output(
        data_format=formats, directory=tmp_path / "out").convert()
    assert report["failed"] == 0
    tables = sorted((tmp_path / "out").rglob("*_mfx.*"))
    tables = [path for path in tables if path.suffix[1:] in formats and path.stem.endswith("_mfx")]
    assert len(tables) == 4
    assert len(list((tmp_path / "out").rglob("*_viewer_metadata.json"))) == 1
    outputs = report["files"][0]["outputs"]
    assert len({item["path"] for item in outputs}) == len(outputs)
    portable = tmp_path / "moved"
    portable.mkdir()
    for table in tables:
        shutil.copy2(table, portable / table.name)
        side = metadata_sidecar_path(table)
        document = json.loads(side.read_text())
        assert document["data_stem"] == table.stem
        assert "data_file" not in document
        shutil.copy2(side, portable / side.name)
    source.unlink()
    for table in tables:
        ds = load_dataset(portable / table.name, apply_sidecar=True)
        for key in ("msr_dataset_did", "acquisition_date", "native_zarr_mfx_attrs",
                    "native_zarr_root_attrs", "mfx_sequence", "mbm_points_by_gri", "mbm_used"):
            assert ds.metadata[key] == direct.metadata[key], (table.name, key)
        np.testing.assert_array_equal(ds.metadata["mbm_points"], direct.metadata["mbm_points"])
        for key in direct.mfx_raw.keys():
            np.testing.assert_array_equal(ds.mfx_raw[key], direct.mfx_raw[key])


def test_reference_sidecar_cannot_attach_to_a_different_acquisition(tmp_path):
    from minflux_viewer.core.loader_metadata_recipe import apply_metadata_recipe
    from minflux_viewer.core.save import build_metadata
    from minflux_viewer.msr.read import Acquisition

    with Acquisition(_modern_acquisition(tmp_path / "one.msr")) as acquisition:
        ds = acquisition.dataset(acquisition.entries[0]["key"])
    recipe = build_metadata(ds, data_filename="other.npy")
    ds.mbm = None
    ds.metadata.pop("mbm_points")
    ds.metadata["msr_dataset_did"] = "different-acquisition"
    applied = apply_metadata_recipe(ds, recipe)
    assert ds.mbm is None
    assert any("reference beads NOT restored" in line for line in applied)


@pytest.mark.parametrize("streamed", [False, True])
def test_standard_numeric_json_restores_nulls_and_exact_finite_values(tmp_path, streamed):
    from minflux_viewer.core.loader_format_readers import _json_columns, _stream_json_columns

    raw = np.zeros(4200, dtype=[("itr", "i4"), ("loc", "f8", (3,)), ("vld", "?"),
                               ("efo", "f8"), ("tid", "i8")])
    raw["loc"] = np.random.default_rng(23).normal(size=(len(raw), 3))
    raw["loc"][0] = [np.nan, np.inf, -np.inf]
    raw["efo"] = np.nan
    raw["tid"] = 2**53 + 7
    raw["vld"] = True
    path = write_raw_array(tmp_path / "data", "json", raw)
    def reject_constant(value):
        raise AssertionError(f"Nonstandard JSON constant: {value}")
    payload = json.loads(path.read_text(), parse_constant=reject_constant)
    assert payload[0]["loc"] == [None, None, None]
    assert payload[0]["efo"] is None
    if streamed:
        columns = _stream_json_columns(path)
    else:
        columns = _json_columns(payload)
    np.testing.assert_array_equal(columns["loc"][1:], raw["loc"][1:])
    assert np.isnan(columns["loc"][0]).all()
    assert np.isnan(columns["efo"]).all()
    np.testing.assert_array_equal(columns["tid"], raw["tid"])


def test_zarr_and_flat_formats_prepare_each_dataset_once_and_release_it(tmp_path, monkeypatch):
    from minflux_viewer.msr.writer import MsrChannel, write_minflux_msr
    from tests.test_msr_entry_identity import _mfx

    source = tmp_path / "two.msr"
    write_minflux_msr(source, [MsrChannel(mfx=_mfx(60, seed=n), name=f"run{n}") for n in (1, 2, 3)])
    references = []
    import minflux_viewer.msr.export as export_module
    original = export_module.canonical_dataset

    def prepare(*args, **kwargs):
        assert all(ref() is None for ref in references), "Previous export dataset retained"
        ds = original(*args, **kwargs)
        assert "loc_x" not in ds.attr, "Raw export must not materialize a display"
        references.append(weakref.ref(ds))
        return ds
    monkeypatch.setattr(export_module, "canonical_dataset", prepare)
    report = ConversionJob().add_file(source).include("mfx").output(
        data_format=["zarr", "npy", "json"], directory=tmp_path / "out").convert()
    assert report["failed"] == 0, report
    assert len(references) == 3
    assert all(ref() is None for ref in references)


def test_direct_columns_equal_the_record_writer_with_mixed_vector_dtypes(tmp_path):
    from minflux_viewer.msr.export import canonical_dataset
    from tests.test_msr_entry_identity import _mfx

    ds = canonical_dataset(_mfx(60, seed=2), name="one", folder="", mbm=None, mbm_meta=None)
    ds.mfx_raw.replace_coordinates(loc_z=np.asarray(ds.mfx_raw["loc_z"], dtype="f4"))
    before = flatten_mfx_array(dataset_to_mfx_array(ds))
    after = dataset_to_mfx_columns(ds)
    assert list(after) == list(before)
    for key in before:
        assert after[key].dtype == before[key].dtype
        np.testing.assert_array_equal(after[key], before[key])


def test_saving_a_legacy_recipe_upgrades_to_the_universal_name(tmp_path):
    from minflux_viewer.core.save import save_processed
    from minflux_viewer.msr.export import canonical_dataset
    from tests.test_msr_entry_identity import _mfx

    ds = canonical_dataset(_mfx(60, seed=2), name="one", folder="", mbm=None, mbm_meta=None)
    path = tmp_path / "one.npy"
    save_processed(ds, data_path=path, fmt="npy")
    side = metadata_sidecar_path(path)
    legacy = path.with_name(path.name + "_viewer_metadata.json")
    document = json.loads(side.read_text())
    document["data_file"] = path.name
    document.pop("data_stem")
    legacy.write_text(json.dumps(document))
    side.unlink()
    ds.cali.z_scaling_factor = 1.7
    save_processed(ds, data_path=path, fmt="npy")
    restored = load_dataset(path, apply_sidecar=True)
    assert restored.cali.z_scaling_factor == 1.7
    restored.cali.z_scaling_factor = 1.8
    save_processed(restored, data_path=None, metadata_dir=tmp_path)
    assert load_dataset(path, apply_sidecar=True).cali.z_scaling_factor == 1.8
    with pytest.raises(ValueError, match="stale"):
        save_processed(ds, data_path=path, fmt="npy", include={"recipe": False})


@pytest.mark.parametrize("scalar_dcr", [False, True])
def test_direct_npy_layout_matches_the_existing_layout_conversion(scalar_dcr):
    from minflux_viewer.core.save import imspector_npy_layout
    from minflux_viewer.msr.export import canonical_dataset
    from tests.test_msr_entry_identity import _mfx

    raw = _mfx(60, seed=2)
    ds = canonical_dataset(raw, name="one", folder="", mbm=None, mbm_meta=None)
    ds.mfx_raw["vld"] = ds.mfx_raw["vld"].astype("u1")
    if scalar_dcr:
        del ds.mfx_raw["dcr_0"]
        del ds.mfx_raw["dcr_1"]
    before = imspector_npy_layout(dataset_to_mfx_array(ds))
    after = dataset_to_mfx_array(ds, imspector_layout=True)
    assert after.dtype == before.dtype
    np.testing.assert_array_equal(after, before)


def test_raw_preparation_does_not_override_reloaded_display_facts(tmp_path):
    from minflux_viewer.core.minflux_zarr import load_minflux_zarr, write_minflux_zarr
    from minflux_viewer.msr.export import canonical_dataset
    from tests.test_msr_entry_identity import _mfx

    raw = _mfx(60, seed=2)
    prepared = canonical_dataset(raw, name="run", folder="", mbm=None,
                                 mbm_meta=None, materialize=False)
    path = write_minflux_zarr(prepared, tmp_path / "run.zarr")
    ds = load_minflux_zarr(path)
    assert ds.metadata["raw_num_itr"] == int(raw["itr"].max()) + 1
    assert ds.metadata["iteration_load_mode"] == "last"
    assert not ds.metadata["includes_invalid"]


def test_packaged_zarr_output_plan_does_not_require_a_flat_sidecar(tmp_path):
    from minflux_viewer.msr.export import _planned_paths, export_arrays
    from tests.test_msr_entry_identity import _mfx

    expected = _planned_paths(tmp_path, "run", ["zarr_zip"], has_mfx=True, has_mbm=False)
    written = export_arrays(str(tmp_path), "run", ["zarr_zip"], _mfx(60, seed=2), None,
                            log=lambda _m: None)
    assert [str(path) for path in expected] == written
    assert all(path.exists() for path in expected)
    assert len(expected) == 1
