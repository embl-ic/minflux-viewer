"""One processing recipe can accompany equivalent data in several formats."""
import json
from types import SimpleNamespace

import pytest

from minflux_viewer.core.loader_metadata_recipe import read_metadata_sidecar
from minflux_viewer.core.metadata_match import acquisition_record_match, match_kind
from minflux_viewer.core.save import build_metadata, metadata_sidecar_path, save_processed
from minflux_viewer.msr.export import canonical_dataset
from tests.test_msr_entry_identity import _mfx


def test_universal_recipe_precedes_older_extension_named_recipes(tmp_path):
    data = tmp_path / "run.npy"
    legacy = tmp_path / "run.npy_viewer_metadata.json"
    legacy.write_text(json.dumps({"minflux_viewer_metadata": 1, "data_file": data.name}))
    assert read_metadata_sidecar(data)[0] == legacy
    universal = metadata_sidecar_path(data)
    universal.write_text(json.dumps({"minflux_viewer_metadata": 1, "data_stem": "run"}))
    for extension in ("npy", "mat", "json", "csv"):
        assert read_metadata_sidecar(data.with_suffix("." + extension))[0] == universal
    universal.write_text("{broken")
    assert read_metadata_sidecar(data) is None, "A broken universal recipe must not activate a stale legacy recipe"


def test_stem_identity_uses_a_physical_file_name_not_a_friendly_label():
    ds = SimpleNamespace(name="run", metadata={}, file=SimpleNamespace(name="other.npy", recent_path=""))
    assert match_kind({"data_stem": "run"}, ds) is None
    assert not acquisition_record_match({"data_stem": "run"}, ds, {"measurement": {}}).accepted
    for extension in ("npy", "mat", "json", "csv"):
        ds.file.name = "run." + extension
        found = acquisition_record_match({"data_stem": "run"}, ds, {"measurement": {}})
        assert found.accepted and not found.verified
    ds.metadata["msr_dataset_did"] = "different"
    assert not acquisition_record_match({"data_stem": "run", "msr_dataset_did": "original"}, ds).accepted


def test_metadata_payload_has_no_output_format_binding(monkeypatch):
    from minflux_viewer.core import save

    fixed_now = save.datetime.now()
    monkeypatch.setattr(save, "datetime", SimpleNamespace(now=lambda: fixed_now))
    ds = canonical_dataset(_mfx(60, seed=2), name="one", folder="", mbm=None, mbm_meta=None)
    payloads = [build_metadata(ds, data_filename="run." + extension) for extension in ("npy", "mat", "json", "csv")]
    assert all(payload == payloads[0] for payload in payloads)
    assert payloads[0]["data_stem"] == "run" and "data_file" not in payloads[0]


@pytest.mark.parametrize("conflict", ["snapshot", "identity"])
def test_incompatible_sibling_cannot_rebind_the_shared_recipe(tmp_path, conflict):
    ds = canonical_dataset(_mfx(60, seed=2), name="one", folder="", mbm=None, mbm_meta=None)
    ds.metadata["msr_dataset_did"] = "first"
    source = tmp_path / "run.npy"
    save_processed(ds, data_path=source, fmt="npy")
    side = metadata_sidecar_path(source)
    before = side.read_bytes(), source.read_bytes()
    if conflict == "identity":
        ds.metadata["msr_dataset_did"] = "second"
    with pytest.raises(ValueError, match="different|Another acquisition"):
        save_processed(ds, data_path=tmp_path / "run.mat", fmt="mat",
                       content="snapshot" if conflict == "snapshot" else "raw")
    assert (side.read_bytes(), source.read_bytes()) == before
    assert not (tmp_path / "run.mat").exists()
