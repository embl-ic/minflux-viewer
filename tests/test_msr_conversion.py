"""MSR conversion exports all supported components without viewer registration."""
from __future__ import annotations

import json

import numpy as np
import pytest

from minflux_viewer.core import formats
from minflux_viewer.msr.conversion import ConversionJob, export_components
from minflux_viewer.msr.msr_parser import parse_general
from minflux_viewer.msr.read import Acquisition
from minflux_viewer.msr.writer import MsrChannel, write_minflux_msr
from tests import test_msr_entry_identity as identity_fixtures
from tests.test_msr_entry_identity import _beads, _mfx

obf_images = identity_fixtures.obf_images


@pytest.fixture
def acquisition_file(tmp_path):
    source = tmp_path / "input" / "one.msr"
    source.parent.mkdir()
    sequence = {"id": "example", "Itr": [{"Mode": {"pattern": "square", "dim": 2}, "patGeoFactor": 0.1}]}
    channel = MsrChannel(mfx=_mfx(80, seed=3), name="run", beads=_beads([12, 15], seed=2),
                         points_by_gri={"12": {"gri": 12, "name": "R113"}, "15": {"gri": 15, "name": "R200"}},
                         used=["R113", "R200"], native_mfx_attrs={"measurement": {
                             "threads": [{"id": "imaging", "sequences": [sequence]},
                                         {"id": "mbm", "sequences": [sequence]}]}})
    write_minflux_msr(source, [channel])
    return source


def test_default_job_exports_native_sequences_bead_names_and_reloadable_data(acquisition_file, tmp_path):
    job = ConversionJob().add_file(acquisition_file).output(data_format="npy", directory=tmp_path / "out")
    report = job.convert()
    assert report["completed"] == 1 and report["failed"] == 0
    directory = tmp_path / "out" / "one"
    arrays = list(directory.glob("*_mfx.npy"))
    assert len(arrays) == 1 and np.load(arrays[0], allow_pickle=False).shape == (80,)
    sequences = sorted(directory.glob("*_sequence_*.json"))
    assert len(sequences) == 2
    for path in sequences:
        assert formats.resolve_open(path).key == "sequence"
    meta = next(directory.glob("*_mbm_metadata.json"))
    assert json.loads(meta.read_text())["content"]["used"] == ["R113", "R200"]
    for path in (meta, directory / "manifest.json", next(directory.glob("*_metadata.json"))):
        spec = formats.resolve_open(path, deep=True)
        assert spec.key == "msr_export_metadata" and not spec.folder_scan


def test_metadata_only_does_not_export_numeric_data(acquisition_file, tmp_path):
    job = ConversionJob().add_file(acquisition_file).include("sequences", "metadata")
    job.output(directory=tmp_path / "metadata")
    result = job.convert()
    assert result["failed"] == 0
    assert not list((tmp_path / "metadata").rglob("*.npy"))
    assert not list((tmp_path / "metadata").rglob("*.zarr"))
    assert len(list((tmp_path / "metadata").rglob("*_sequence_*.json"))) == 2


def test_config_round_trip_is_private_and_folder_recursion_is_per_input(acquisition_file, tmp_path):
    nested = acquisition_file.parent / "nested"
    nested.mkdir()
    (nested / "two.msr").write_bytes(acquisition_file.read_bytes())
    job = ConversionJob().add_folder(acquisition_file.parent).output(directory=tmp_path / "out")
    assert len(job.plan()["files"]) == 1
    job.add_file(nested / "two.msr")
    assert len(job.plan()["files"]) == 2
    config = job.to_config()
    clone = ConversionJob.from_config(json.loads(json.dumps(config)))
    config["inputs"].clear()
    assert len(clone.plan()["files"]) == 2
    recursive = ConversionJob().add_folder(acquisition_file.parent, recursive=True)
    recursive.output(directory=tmp_path / "out2", layout="mirror")
    paths = [item["directory"] for item in recursive.plan()["files"]]
    assert str(tmp_path / "out2" / "nested" / "two") in paths


def test_overlap_is_refused_and_empty_folder_is_an_explicit_empty_plan(tmp_path):
    folder = tmp_path / "empty"
    folder.mkdir()
    job = ConversionJob().add_folder(folder).output(directory=tmp_path / "out")
    assert job.convert()["files"] == []
    job.output(directory=folder / "out")
    with pytest.raises(ValueError, match="outside"):
        job.plan()


def test_error_and_skip_preserve_existing_output(acquisition_file, tmp_path):
    job = ConversionJob().add_file(acquisition_file).output(data_format="npy", directory=tmp_path / "out")
    assert job.convert()["completed"] == 1
    assert job.convert()["failed"] == 1
    before = {path: path.read_bytes() for path in (tmp_path / "out").rglob("*") if path.is_file()}
    job.output(data_format="npy", directory=tmp_path / "out", conflict="skip")
    assert job.convert()["completed"] == 1
    assert all(path.read_bytes() == data for path, data in before.items())


def test_mbm_only_flat_export_and_explicit_zarr_validation(acquisition_file, tmp_path):
    job = ConversionJob().add_file(acquisition_file).include("mbm")
    job.output(data_format="npy", directory=tmp_path / "out")
    assert job.convert()["completed"] == 1
    assert not list((tmp_path / "out").rglob("*_mfx.npy"))
    assert list((tmp_path / "out").rglob("*_mbm.npy"))
    job.output(directory=tmp_path / "out2")
    assert job.convert()["failed"] == 1
    assert not list((tmp_path / "out2").rglob("*.zarr"))


def test_fields_apply_only_to_export_and_empty_source_has_no_revision(acquisition_file, tmp_path):
    from types import SimpleNamespace

    from minflux_viewer.msr.entry_identity import dataset_items, stamp_source

    parsed = parse_general(str(acquisition_file), str(tmp_path), log=lambda _line: None)
    key, entry = dataset_items(parsed)[0]
    fields = {key: {"checked": True, "mfx": ["loc", "tim", "itr", "vld"], "mbm": []}}
    out = tmp_path / "out"
    export_components(parsed, out, ["npy"], ["mfx"], fields=fields)
    saved = np.load(next(out.glob("*_mfx.npy")), allow_pickle=False)
    assert {"loc", "tim", "itr", "vld"} <= set(saved.dtype.names)
    assert "eco" not in saved.dtype.names
    assert "eco" in entry["_mfx"].dtype.names
    ds = SimpleNamespace(metadata={})
    stamp_source(ds, entry=entry, msr_path="", key=key)
    assert ds.metadata["msr_source_path"] == ""
    assert "msr_source_size" not in ds.metadata


def test_context_handle_detaches_data_and_rejects_access_after_close(acquisition_file):
    with Acquisition(acquisition_file) as handle:
        key = handle.entries[0]["key"]
        dataset = handle.dataset(key)
        assert len(handle.sequences(key)) == 2
        assert handle.mbm(key)["used"] == ["R113", "R200"]
        assert dataset.metadata["msr_dataset_key"] == key
    assert dataset.prop.num_loc > 0
    with pytest.raises(RuntimeError, match="closed"):
        _ = handle.entries


def test_public_nested_service_and_progress_contract(acquisition_file, tmp_path):
    from minflux_viewer.api.io import Io, msr

    assert Io.msr is msr
    original = msr.job().add_file(acquisition_file).include("sequences", "metadata")
    original.output(directory=tmp_path / "out")
    job = msr.from_config(original.to_config())
    seen = []
    report = job.convert(progress=lambda done, total, label: seen.append((done, total, label)))
    assert report["completed"] == 1
    assert seen and seen[-1][0:2] == (1, 1)
    with msr.read(acquisition_file) as handle:
        assert handle.dataset(handle.entries[0]["key"]).prop.num_loc > 0


def test_public_service_imports_without_qt():
    import subprocess
    import sys

    script = ("import sys; from minflux_viewer.api.io import msr; "
              "assert not any(k.startswith(('PyQt', 'PySide')) for k in sys.modules); "
              "assert msr.job().to_config()['components']")
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_embedded_images_keep_case_colliding_series_distinct(tmp_path, obf_images):
    import tifffile

    from minflux_viewer.core.minflux_zarr import _export_embedded_images

    source = tmp_path / "source.msr"
    source.write_bytes(b"mock-source")
    first, second = obf_images.add(4, 1), obf_images.add(7, 2)
    target = tmp_path / "project"
    records = _export_embedded_images(target, [], [], [], [
        {"raw_index": 4, "name": "Ch1", "msr_path": str(source)},
        {"raw_index": 7, "name": "ch1", "msr_path": str(source)}])
    assert len({record["path"].casefold() for record in records}) == 2
    np.testing.assert_array_equal(tifffile.imread(target / records[0]["path"]), first)
    np.testing.assert_array_equal(tifffile.imread(target / records[1]["path"]), second)


def test_image_only_exports_include_parsed_file_metadata(tmp_path, obf_images):
    import tifffile

    pixels = obf_images.add(4, 3)
    parsed = {"mode": "legacy", "msr": "source.msr", "metadata": {"OME": {"name": "overview"}},
              "metadata_xml": "<OME/>", "image_series": [{"raw_index": 4, "name": "overview"}]}
    out = tmp_path / "images"
    outcomes = export_components(parsed, out, ["zarr"], ["images", "metadata"])
    np.testing.assert_array_equal(tifffile.imread(out / "overview.tif"), pixels)
    document = json.loads((out / "source_metadata.json").read_text())
    assert document["content"]["metadata_xml"] == "<OME/>"
    assert formats.resolve_open(out / "source_metadata.json").key == "msr_export_metadata"
    assert str(out / "overview.tif") in {item["path"] for item in outcomes}
    assert json.loads((out / "manifest.json").read_text())["content"]["outputs"] == outcomes


def test_missing_declared_minflux_stack_is_a_file_failure(acquisition_file, tmp_path):
    parsed = parse_general(str(acquisition_file), str(tmp_path), log=lambda _line: None)
    parsed["obf_stacks"].append({"raw_index": 99, "minflux_type": "data"})
    job = ConversionJob().add_file(acquisition_file).output(directory=tmp_path / "out")
    job._parsed[str(acquisition_file)] = parsed
    result = job.convert()
    assert result["failed"] == 1 and result["completed"] == 0
    assert "99" in result["files"][0]["error"]
    assert not list((tmp_path / "out").rglob("*.zarr"))


def test_stale_uninspected_content_selections_are_refused(acquisition_file, tmp_path):
    stat = acquisition_file.stat()
    job = ConversionJob().add_file(acquisition_file).output(directory=tmp_path / "out")
    job._config["overrides"][str(acquisition_file)] = {
        "revision": [stat.st_size, stat.st_mtime_ns - 1], "images": [0], "fields": {}}
    report = job.convert()
    assert report["failed"] == 1 and report["completed"] == 0
    assert "saved content selections" in report["files"][0]["error"]
