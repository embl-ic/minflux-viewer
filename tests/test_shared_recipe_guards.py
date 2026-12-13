"""Every route that writes a shared processing recipe honours the same guard.

One ``<stem>_viewer_metadata.json`` now serves every flat table with that stem,
and a save refuses to rebind it to a different acquisition or to a raw/baked
mix-up. The guard has to see the real folder: a route that runs it on its
staging copy, or not at all, can still replace a sibling's recipe. Adding a
format to an existing export must also keep working now that the recipe is
shared rather than per format.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from minflux_viewer.core.loader_metadata_recipe import read_metadata_sidecar
from minflux_viewer.core.save import metadata_sidecar_path, save_processed
from minflux_viewer.msr.export import canonical_dataset
from tests.test_msr_entry_identity import _mfx


def _dataset(did: str, name: str = "one"):
    ds = canonical_dataset(_mfx(60, seed=2), name=name, folder="", mbm=None, mbm_meta=None)
    ds.metadata["msr_dataset_did"] = did
    return ds


def _legacy_recipe(data: Path) -> Path:
    """Turn the universal recipe beside *data* into the extension-bearing name
    the Reader wrote before the universal sidecar (still read as a fallback)."""
    side = metadata_sidecar_path(data)
    document = json.loads(side.read_text(encoding="utf-8"))
    document["data_file"] = data.name
    document.pop("data_stem", None)
    legacy = data.with_name(data.name + "_viewer_metadata.json")
    legacy.write_text(json.dumps(document), encoding="utf-8")
    side.unlink()
    return legacy


@pytest.mark.parametrize("conflict", ["snapshot", "identity"])
def test_a_scripted_save_cannot_rebind_an_existing_export_recipe(tmp_path, conflict):
    """``mfv.io.save`` beside an existing Reader export (older recipe name)."""
    from minflux_viewer.core.dataset_io import save_dataset

    export = tmp_path / "run_mfx.npy"
    save_processed(_dataset("first"), data_path=export, fmt="npy")
    legacy = _legacy_recipe(export)
    other = _dataset("first" if conflict == "snapshot" else "second")
    with pytest.raises(ValueError, match="different|Another acquisition"):
        save_dataset(other, tmp_path / "run_mfx.mat", fmt="mat",
                     content="snapshot" if conflict == "snapshot" else "raw")
    assert read_metadata_sidecar(export)[0] == legacy
    assert not (tmp_path / "run_mfx.mat").exists()


def test_an_overlay_group_save_cannot_rebind_another_acquisitions_recipe(tmp_path):
    from minflux_viewer.core.overlay_save import save_overlay_group

    save_processed(_dataset("first"), data_path=tmp_path / "ch1.npy", fmt="npy")
    side = metadata_sidecar_path(tmp_path / "ch1.npy")
    before = side.read_bytes()
    group = [_dataset("second", "ch1"), _dataset("third", "ch2")]
    with pytest.raises(ValueError, match="Another acquisition"):
        save_overlay_group(group, tmp_path, "mat", names=["ch1", "ch2"])
    assert side.read_bytes() == before
    assert not (tmp_path / "ch1.mat").exists()


def test_a_snapshot_beside_a_saved_msr_cannot_replace_its_recipe(tmp_path):
    from minflux_viewer.core.save import write_metadata_sidecar
    from minflux_viewer.msr.writer import write_datasets_msr

    ds = _dataset("first")
    ds.cali.z_scaling_factor = 0.7
    # Emulate an older viewer-written MSR; new application saves refuse MSR.
    write_datasets_msr(tmp_path / "run.msr", [ds])
    side = metadata_sidecar_path(tmp_path / "run.msr")
    write_metadata_sidecar(ds, side, data_filename="run.msr")
    before = side.read_bytes()
    with pytest.raises(ValueError, match="different"):
        save_processed(ds, data_path=tmp_path / "run.npy", fmt="npy", content="snapshot")
    assert side.read_bytes() == before


def _source(path: Path) -> Path:
    from minflux_viewer.msr.writer import MsrChannel, write_minflux_msr

    path.parent.mkdir(parents=True, exist_ok=True)
    write_minflux_msr(path, [MsrChannel(mfx=_mfx(60, seed=2), name="run")])
    return path


def _convert(source: Path, out: Path, fmt: str, conflict: str):
    from minflux_viewer.msr.conversion import ConversionJob

    return ConversionJob().add_file(source).include("mfx").output(
        data_format=fmt, directory=out, conflict=conflict).convert()


@pytest.mark.parametrize("formats", [["npy"], ["npy", "zarr"]])
def test_a_flat_recipe_records_the_acquisition_id_of_its_entry(tmp_path, formats):
    """A legacy (m2205) entry has its DID only on the OBF stack, not in the
    Zarr attributes: the direct open stamps it, so the recipe must carry it,
    whether or not Viewer Zarr is exported in the same run."""
    from minflux_viewer.msr.conversion import export_components
    from tests.test_msr_entry_identity import _entry, _parsed

    parsed = _parsed([_entry(3, "run", did="did-legacy", mfx=_mfx(60, seed=1))])
    export_components(parsed, tmp_path, formats, {"mfx"})
    recipe = json.loads((tmp_path / "run_mfx_viewer_metadata.json").read_text(encoding="utf-8"))
    assert recipe.get("msr_dataset_did") == "did-legacy"


@pytest.mark.parametrize("conflict", ["skip", "error"])
def test_add_a_new_format_beside_an_earlier_export(tmp_path, conflict):
    from minflux_viewer.msr.msr_parser import parse_general
    from minflux_viewer.msr.session import state_namespace_for
    from minflux_viewer.msr.session_export import existing_export_targets

    source = _source(tmp_path / "in" / "one.msr")
    assert _convert(source, tmp_path / "out", "mat", "error")["completed"] == 1
    recipe = next((tmp_path / "out" / "one").glob("*_viewer_metadata.json"))
    before = recipe.read_bytes()
    parsed = parse_general(str(source), str(tmp_path), log=lambda _line: None)
    assert existing_export_targets(parsed, state_namespace_for(parsed), str(recipe.parent), ["npy"]) == []
    report = _convert(source, tmp_path / "out", "npy", conflict)
    assert report["completed"] == 1, report["files"][0].get("error")
    assert {item["status"] for item in report["files"][0]["outputs"]} == {"written", "shared"}
    if conflict == "skip":
        assert recipe.read_bytes() == before
    tables = sorted(path.name for path in (tmp_path / "out" / "one").glob("*_mfx.*"))
    assert tables == ["run_mfx.mat", "run_mfx.npy"]


@pytest.mark.parametrize("route", ["metadata_only", "explicit_sidecar"])
@pytest.mark.parametrize("conflict", ["identity", "snapshot"])
def test_metadata_only_saves_cannot_rebind_existing_recipes(tmp_path, route, conflict):
    from minflux_viewer.core.save import write_metadata_sidecar

    data = tmp_path / "run.npy"
    save_processed(_dataset("first"), data_path=data, fmt="npy",
                   content="snapshot" if conflict == "snapshot" else "raw")
    recipe = metadata_sidecar_path(data)
    before = recipe.read_bytes()
    ds = _dataset("second" if conflict == "identity" else "first")
    ds.file.name, ds.file.folder = data.name, str(tmp_path)
    with pytest.raises(ValueError, match="different|Another acquisition"):
        if route == "metadata_only":
            save_processed(ds)
        else:
            write_metadata_sidecar(ds, recipe, data_filename=data.name)
    assert recipe.read_bytes() == before


def test_corrupt_sibling_recipe_error_names_the_file(tmp_path):
    data = tmp_path / "run.npy"
    save_processed(_dataset("first"), data_path=data, fmt="npy")
    recipe = metadata_sidecar_path(data)
    recipe.write_text("{broken", encoding="utf-8")
    with pytest.raises(ValueError, match="run_viewer_metadata.json"):
        save_processed(_dataset("first"), data_path=data.with_suffix(".mat"), fmt="mat")
    assert recipe.read_text(encoding="utf-8") == "{broken"


def test_snapshot_siblings_cannot_disagree_on_filter_mode(tmp_path):
    ds = _dataset("first")
    data = tmp_path / "run.npy"
    save_processed(ds, data_path=data, fmt="npy", content="snapshot", filter_mode="flag")
    recipe = metadata_sidecar_path(data)
    before = recipe.read_bytes()
    with pytest.raises(ValueError, match="Different baked"):
        save_processed(ds, data_path=data.with_suffix(".mat"), fmt="mat",
                       content="snapshot", filter_mode="apply")
    assert recipe.read_bytes() == before
