"""Complete hierarchical metadata exports contain headers and attrs, never chunks."""
import json

import numpy as np
import pytest

from minflux_viewer.core import formats
from minflux_viewer.core.msr_export_metadata import MARKER
from minflux_viewer.msr.conversion import ConversionJob, export_components, write_json
from minflux_viewer.msr.entry_identity import dataset_items
from minflux_viewer.msr.metadata_tree import metadata_tree, store_tree
from minflux_viewer.msr.msr_parser import parse_general
from minflux_viewer.utils import zarr2
from tests import test_msr_conversion as fixtures

acquisition_file = fixtures.acquisition_file


def _nodes(root):
    pending = [root]
    result = {}
    while pending:
        node = pending.pop()
        result[node["path"]] = node
        pending.extend(node["children"])
    return result


@pytest.mark.parametrize("directory", [False, True])
def test_all_native_zattrs_survive_including_attribute_only_nodes(tmp_path, directory):
    store = {".zattrs": b'{"root":true}', "grd/alone/.zattrs": b'{"value":[1,2],"children":"native name"}',
             "grd/empty/.zattrs": b'{}', "mfx/.zarray": json.dumps({"zarr_format": 2, "shape": [1], "chunks": [1],
             "dtype": "<f8", "compressor": None, "fill_value": 0, "order": "C", "filters": None}).encode(),
             "mfx/0": b"this pixel/numeric chunk must never be read"}
    if directory:
        for key, value in store.items():
            path = tmp_path / key
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(value)
        source = tmp_path
    else:
        source = store
    nodes = _nodes(store_tree(source))
    assert nodes[""]["zattrs"] == {"root": True}
    assert nodes["grd/alone"]["zattrs"] == {"value": [1, 2], "children": "native name"}
    assert nodes["grd/empty"]["zattrs"] == {}
    assert nodes["mfx"]["zattrs"] is None
    assert nodes["mfx"]["kind"] == "array"
    assert nodes["grd"]["zattrs"] is None


def test_whole_tree_metadata_ignores_numeric_exclusions_and_places_images(acquisition_file, tmp_path):
    parsed = parse_general(str(acquisition_file), str(tmp_path), log=lambda _line: None)
    key, entry = dataset_items(parsed)[0]
    parsed["image_series"] = [{"raw_index": 2, "name": "linked", "source_did": entry["did"]},
                              {"raw_index": 5, "name": "parallel"}]
    out = tmp_path / "metadata"
    export_components(parsed, out, ["npy"], ["metadata"], fields={key: {"checked": False}})
    document = json.loads((out / "metadata_tree.json").read_text(encoding="utf-8"))
    assert document[MARKER]["kind"] == "metadata_tree"
    root = document["content"]
    dataset = next(node for node in root["children"] if node["kind"] == "dataset")
    assert dataset["key"] == key
    assert next(node for node in dataset["children"] if node["name"] == "mfx")["zattrs"]["measurement"]
    assert any(node["name"] == "linked" for node in dataset["children"])
    assert any(node["name"] == "parallel" for node in root["children"])
    assert formats.resolve_open(out / "metadata_tree.json", deep=True).key == "msr_export_metadata"
    assert not list(out.glob("*.npy"))


def test_single_empty_root_and_image_only_are_valid_json(tmp_path):
    for parsed in ({"msr": "empty.msr"}, {"msr": "image.msr", "image_series": [{"name": "Ch1", "raw_index": 0}]}):
        document = metadata_tree(parsed)
        path = tmp_path / (parsed["msr"] + ".json")
        write_json(path, document, "error")
        assert json.loads(path.read_text())["kind"] == "msr_file"
    assert store_tree({}) == {"name": "", "kind": "group", "path": "", "zattrs": None, "children": []}


def test_size_depends_on_metadata_and_headers_not_array_length(tmp_path):
    sizes = []
    for count in (10, 1000000):
        store = {}
        root = zarr2.open(store, mode="w")
        root["mfx"] = np.zeros(count)
        root["mfx"].attrs["description"] = "same metadata"
        output = tmp_path / f"{count}.json"
        write_json(output, store_tree(store), "error")
        sizes.append(output.stat().st_size)
    assert abs(sizes[1] - sizes[0]) < 30
    assert max(sizes) < 2000


def test_malformed_attrs_fail_without_replacing_existing_json(tmp_path):
    output = tmp_path / "metadata.json"
    output.write_text("original")
    with pytest.raises(json.JSONDecodeError):
        write_json(output, store_tree({".zattrs": b"malformed"}), "overwrite")
    assert output.read_text() == "original"
    with pytest.raises(ValueError, match="JSON object"):
        store_tree({".zattrs": b"[]"})


def test_default_batch_report_and_manifest_include_hierarchy(acquisition_file, tmp_path):
    report = ConversionJob().add_file(acquisition_file).output(data_format="npy", directory=tmp_path / "out").convert()
    assert report["completed"] == 1
    output = tmp_path / "out" / "one"
    manifest = json.loads((output / "manifest.json").read_text())["content"]
    assert any(item["path"].endswith("metadata_tree.json") for item in manifest["outputs"])


def test_excluding_dataset_excludes_its_images_but_keeps_file_images(acquisition_file, tmp_path, monkeypatch):
    from minflux_viewer.msr import conversion
    parsed = parse_general(str(acquisition_file), str(tmp_path), log=lambda _line: None)
    key, entry = dataset_items(parsed)[0]
    parsed["image_series"] = [{"raw_index": 2, "name": "linked", "source_did": entry["did"]},
                              {"raw_index": 5, "name": "parallel"}]
    captured = []
    monkeypatch.setattr(conversion, "export_parsed_result", lambda *_args, **kw: captured.append(kw["image_indices"]))
    export_components(parsed, tmp_path / "out", ["npy"], ["images"], fields={key: {"checked": False}})
    assert captured == [{5}]
