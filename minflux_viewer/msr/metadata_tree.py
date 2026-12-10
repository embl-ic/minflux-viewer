"""Lossless native attribute hierarchy without reading any localization/image chunks."""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

from .entry_identity import dataset_items, entry_title


def store_tree(store, *, name="", check_cancelled=None):
    """Inventory metadata keys, including attribute-only nodes omitted by visitors.

    ``zattrs=None`` means absent; ``{}`` preserves an explicitly empty .zattrs.
    Children are lists so native names cannot collide with schema properties.
    """
    if isinstance(store, (str, Path)):
        directory = Path(store)
        keys = [path.relative_to(directory).as_posix() for path in directory.rglob(".*")
                if path.name in {".zattrs", ".zarray", ".zgroup"} and path.is_file()]
        def read(key):
            return (directory / key).read_bytes()
    elif isinstance(store, Mapping):
        keys = [key for key in store if key.rsplit("/", 1)[-1] in {".zattrs", ".zarray", ".zgroup"}]
        def read(key):
            return store[key]
    elif store is None:
        keys = []
        def read(key):
            raise KeyError(key)
    else:
        raise TypeError(f"Unsupported metadata store: {type(store).__name__}")
    nodes = {"": dict(name=name, path="", kind="group", zattrs=None, children=[])}
    def node(path):
        if path not in nodes:
            parent, _, basename = path.rpartition("/")
            parent_node = node(parent)
            nodes[path] = dict(name=basename, path=path, kind="group", zattrs=None, children=[])
            parent_node["children"].append(nodes[path])
        return nodes[path]
    for key in sorted(keys):
        if check_cancelled is not None:
            check_cancelled()
        path, _, basename = key.rpartition("/")
        target = node(path)
        document = json.loads(read(key))
        if not isinstance(document, dict):
            raise ValueError(f"{key} must contain a JSON object")
        if basename == ".zattrs":
            target["zattrs"] = document
        elif basename == ".zarray":
            target["kind"] = "array"
            target["zarray"] = document
        else:
            target["zgroup"] = document
    # Structured field rows in the parsed view are dtype descriptors, not
    # separate zarr nodes. Include them explicitly without fabricating attrs.
    from minflux_viewer.utils.zarr2 import dtype_from_json

    from .io import _dtype_fields_tree
    for target in list(nodes.values()):
        if target["kind"] == "array":
            header = target["zarray"]
            dtype = dtype_from_json(header["dtype"])
            target["fields"] = _dtype_fields_tree(dtype, (header.get("shape") or [0])[0])
    return nodes[""]


def metadata_tree(parsed, *, file_metadata=None, check_cancelled=None):
    """One self-contained file hierarchy, independent of numeric export choices."""
    root = dict(name=Path(parsed.get("msr") or "unknown.msr").name, kind="msr_file",
                path=str(parsed.get("msr") or ""), zattrs=None, children=[])
    if file_metadata is not None:
        root["metadata"] = file_metadata
    owners = {}
    for key, entry in dataset_items(parsed):
        child = store_tree(entry.get("zroot"), name=entry_title(parsed, key, entry), check_cancelled=check_cancelled)
        child.update(kind="dataset", key=key, did=entry.get("did"), obf_stack_index=entry.get("obf_stack_index"))
        root["children"].append(child)
        if entry.get("did"):
            owners.setdefault(entry["did"], []).append(child)
    for image in parsed.get("image_series") or []:
        if check_cancelled is not None:
            check_cancelled()
        child = dict(name=image.get("name", "Image series"), kind="image_series", zattrs=None,
                     metadata=dict(image), children=[])
        candidates = owners.get(image.get("source_did"), [])
        (candidates[0] if len(candidates) == 1 else root)["children"].append(child)
    return root
