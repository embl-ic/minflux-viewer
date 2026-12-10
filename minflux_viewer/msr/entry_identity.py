"""Per-source dataset keys and authoritative arrays for parsed MSR entries."""

from __future__ import annotations

import copy
from collections import Counter
from pathlib import Path


def entry_label(entry: dict) -> str:
    return str(entry.get("display_name") or entry.get("did") or "dataset")


def dataset_items(parsed: dict) -> list[tuple[str, dict]]:
    """File-order entries keyed by stack, with explicit old-parser fallbacks.

    Older/synthetic parses without stack locators retain unambiguous labels.
    Repeated labels get ordinal keys instead of sharing an array or selection.
    These keys are scoped to this source revision, never to other files.
    """
    entries = parsed.get("datasets") or []
    counts = Counter(entry_label(entry) for entry in entries)
    stack_keys = set()
    for entry in entries:
        stack = entry.get("obf_stack_index")
        if stack is not None:
            if isinstance(stack, bool) or int(stack) != stack or int(stack) < 0:
                raise ValueError(f"Invalid MSR stack index: {stack!r}")
            stack_keys.add(f"obf:{int(stack)}")
    reserved = stack_keys | {label for label, count in counts.items() if count == 1}
    result = []
    used = set()
    for ordinal, entry in enumerate(entries):
        stack = entry.get("obf_stack_index")
        label = entry_label(entry)
        if stack is not None:
            key = f"obf:{int(stack)}"
        elif counts[label] == 1 and label not in stack_keys:
            key = label
        else:
            key = f"entry:{ordinal}"
            while key in reserved or key in used:
                key = ":" + key
        if key in used:
            raise ValueError(f"Repeated MSR dataset identity: {key}")
        used.add(key)
        result.append((key, entry))
    return result


def entry_key(parsed: dict, entry: dict) -> str:
    for key, candidate in dataset_items(parsed):
        if candidate is entry:
            return key
    raise ValueError("Dataset entry does not belong to this MSR parse")


def entry_title(parsed: dict, key: str, entry: dict) -> str:
    label = entry_label(entry)
    if sum(entry_label(item) == label for _, item in dataset_items(parsed)) > 1:
        return f"{label} [{key}]"
    return label


def dataset_title(parsed: dict, key: str) -> str:
    """Display/record name for a source key, including old-parser callers."""
    for candidate_key, entry in dataset_items(parsed):
        if candidate_key == key:
            return entry_title(parsed, key, entry)
    return key


def entry_selection(parsed: dict, key: str, entry: dict | None, selection: dict) -> dict:
    if key in selection:
        return selection[key]
    if entry is not None:
        label = entry_label(entry)
        if label in selection:
            if sum(entry_label(item) == label for _, item in dataset_items(parsed)) != 1:
                raise ValueError(f"Ambiguous MSR dataset selection for {label!r}")
            return selection[label]
    return {"checked": True, "mfx": None, "mbm": None}


def entry_component(parsed: dict, key: str, entry: dict, field: str, mapping: dict):
    """An explicit per-entry value wins, including an explicit absent value."""
    if field in entry:
        return entry[field]
    if key in mapping:
        return mapping[key]
    label = entry_label(entry)
    if sum(entry_label(item) == label for _, item in dataset_items(parsed)) == 1:
        return mapping.get(label)
    if label in mapping:
        raise ValueError(f"Ambiguous name-keyed MSR component for {label!r}")
    return None


def component_map(parsed: dict, field: str, mapping: dict) -> dict:
    items = dataset_items(parsed)
    if not items:
        return dict(mapping)
    result = {}
    for key, entry in items:
        value = entry_component(parsed, key, entry, field, mapping)
        if field == "_mbm_meta":
            value = corrected_mbm_metadata(entry, value)
        if value is not None:
            result[key] = value
    return result


def recorded_mbm_metadata(entry: dict, metadata):
    """Full native bead naming and recorded selection, without working edits."""
    from .io import read_zarr_attrs

    result = dict(metadata or {})
    store = entry.get("zroot")
    def attrs(path):
        try:
            return read_zarr_attrs(store, path) or {}
        except KeyError:
            return {}

    if store is not None:
        if not result.get("points_by_gri"):
            result["points_by_gri"] = attrs("grd/mbm/points").get(
                "points_by_gri", {})
        if "used" not in result:
            bead_attrs = attrs("mbm") or attrs("grd/mbm")
            result["used"] = bead_attrs.get("used", [])
    return result or None


def corrected_mbm_metadata(entry: dict, metadata):
    """Effective bead selection beside corrected coordinates; source attrs stay raw."""
    correction = entry.get("drift_correction")
    if not correction:
        return metadata
    result = dict(recorded_mbm_metadata(entry, metadata) or {})
    pbg = dict(result.get("points_by_gri") or {})
    names = {}
    for key, info in pbg.items():
        if isinstance(info, dict):
            try:
                raw_gri = info.get("gri", key)
                if raw_gri is None:
                    continue
                gri = int(raw_gri)
            except (TypeError, ValueError, OverflowError):
                continue
            names[gri] = str(info.get("name") or key)
    used = []
    for gri in correction["gris"]:
        name = names.get(int(gri), str(gri))
        if int(gri) not in names:
            pbg[str(gri)] = {"gri": int(gri), "name": name}
        used.append(name)
    result.update(points_by_gri=pbg, used=used)
    return result


def stamp_source(ds, *, entry: dict, msr_path, key: str) -> None:
    """Original source locator and correction provenance, shared by import/export."""
    source_path = str(msr_path) if msr_path is not None else ""
    ds.metadata["msr_source_path"] = source_path
    ds.metadata["msr_dataset_key"] = key
    ds.metadata["msr_dataset_name"] = entry_label(entry)
    ds.metadata["msr_dataset_did"] = str(entry.get("did") or "")
    if entry.get("drift_correction"):
        ds.metadata["msr_drift_correction"] = copy.deepcopy(entry["drift_correction"])
    if entry.get("obf_stack_index") is not None:
        ds.metadata["msr_dataset_stack_index"] = int(entry["obf_stack_index"])
    if not source_path.strip():
        return
    revision = entry.get("_source_revision")
    if revision is not None:
        ds.metadata["msr_source_size"], ds.metadata["msr_source_mtime_ns"] = revision
        return
    try:
        source_stat = Path(source_path).stat()
    except OSError:
        pass
    else:
        ds.metadata["msr_source_size"] = source_stat.st_size
        ds.metadata["msr_source_mtime_ns"] = source_stat.st_mtime_ns
