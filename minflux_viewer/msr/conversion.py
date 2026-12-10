"""Qt-free MSR conversion jobs; path-based conflicts, no resume receipts."""
from __future__ import annotations

import copy
import json
import os
from dataclasses import asdict, is_dataclass
from pathlib import Path

import numpy as np

from minflux_viewer.core.file_transactions import destination_locks, file_transaction
from minflux_viewer.core.folder_policy import MSR_READER_BATCH, is_link, scan_folder
from minflux_viewer.core.msr_export_metadata import payload

from .entry_identity import corrected_mbm_metadata, dataset_items, entry_selection, entry_title
from .session import state_namespace_for
from .session_export import (
    export_parsed_result,
    prepare_export_output_dir,
    safe_export_stem,
    unique_export_stem,
)

COMPONENTS = ("mfx", "mbm", "sequences", "images", "metadata", "search")
FORMATS = ("zarr", "mat", "npy", "json", "csv")


def _json_value(value):
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Not JSON serializable: {type(value).__name__}")


def write_component(target, writer, conflict):
    target = Path(target)
    with destination_locks([target]):
        if target.is_symlink():
            raise FileExistsError(target)
        if target.exists() and conflict == "skip":
            if not target.is_file():
                raise IsADirectoryError(target)
            return {"path": str(target), "status": "skipped"}
        with file_transaction([target], overwrite=conflict == "overwrite") as staged:
            writer(staged[target])
    return {"path": str(target), "status": "written"}


def write_json(target, document, conflict):
    def writer(path):
        with path.open("w", encoding="utf-8") as stream:
            json.dump(document, stream, indent=2, ensure_ascii=False, default=_json_value)
            stream.write("\n")
    return write_component(target, writer, conflict)


def native_metadata(entry):
    from minflux_viewer.utils import zarr2

    store = entry.get("zroot")
    if store is None:
        return {}
    root = zarr2.open(store, mode="r")
    result = {"": dict(root.attrs)}
    root.visititems(lambda path, node: result.update({path: dict(node.attrs)}))
    return result


def file_metadata(parsed):
    return {key: copy.deepcopy(parsed.get(key)) for key in (
        "mode", "metadata", "metadata_xml", "legacy_series_tree", "obf_stacks",
        "image_series", "did_label_map", "acquisition_rois", "source_revision") if key in parsed}


def validate_minflux_entries(parsed):
    declared = {int(stack["raw_index"]) for stack in parsed.get("obf_stacks") or []
                if stack.get("minflux_type") == "data"}
    decoded = {entry.get("obf_stack_index") for _key, entry in dataset_items(parsed)}
    if declared - decoded:
        raise ValueError(f"MINFLUX stacks {sorted(declared - decoded)} could not be decoded; inspect the source before converting.")


class _ConversionRun:
    """Keep partial outcomes even when a caller's checkpoint unwinds the job."""

    def __init__(self, owner, plan):
        self.owner, self.plan = owner, plan
        self.results = []
        self.current = None
        self.in_callback = False

    def report(self):
        return {"files": self.results, "skipped": self.plan["skipped"],
                **{status: sum(item["status"] == status for item in self.results)
                   for status in ("completed", "failed", "stopped", "pending")}}

    def call(self, callback, *args):
        if callback is not None:
            self.in_callback = True
            callback(*args)
            self.in_callback = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, _traceback):
        if exc is not None:
            if self.current is not None:
                self.current.update(status="stopped" if self.in_callback else "failed", error=str(exc))
                self.results.append(self.current)
            processed = {item["source"] for item in self.results}
            self.results.extend({**item, "status": "pending", "outputs": []}
                                for item in self.plan["files"] if item["source"] not in processed)
            exc.report = copy.deepcopy(self.report())
        self.owner._report = copy.deepcopy(self.report())
        return False


def export_components(parsed, out_dir, formats, components, *, fields=None,
                      image_indices=None, image_names=None, conflict="error", progress=None,
                      check_cancelled=None, sequence_selection=None, outcomes=None):
    """Export numeric data plus marked JSON/OME-TIFF companions from one parse."""
    from minflux_viewer.core.acquisition_sequence import sequences_from_mfx_attrs
    from minflux_viewer.utils import zarr2

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    components = set(components)
    state = state_namespace_for(parsed)
    entries = dataset_items(parsed)
    if "zarr" in formats and "mfx" not in components and "mbm" in components:
        raise ValueError("MBM-only export needs MAT, NPY, JSON or CSV; Viewer Zarr requires MFX data.")
    outcomes = [] if outcomes is None else outcomes
    selections = {}
    for key, entry in entries:
        selection = dict(entry_selection(parsed, key, entry, fields or {}))
        if "mfx" not in components:
            selection["mfx"] = set()
        if "mbm" not in components:
            selection["mbm"] = set()
        selections[key] = selection
    if "images" in components:
        # A uniquely DID-linked image belongs to its dataset. File-level or
        # ambiguous associations remain independent of dataset inclusion.
        owners = {}
        for key, entry in entries:
            if entry.get("did"):
                owners.setdefault(entry["did"], []).append(key)
        allowed = {int(image["raw_index"]) for image in parsed.get("image_series") or []
                   if len(owners.get(image.get("source_did"), [])) != 1
                   or selections[owners[image["source_did"]][0]].get("checked", True)}
        if parsed.get("image_series") is not None:
            image_indices = allowed if image_indices is None else allowed & set(image_indices)
    last_progress = [0.0, 1.0]
    def numeric_progress(done, total, label):
        last_progress[:] = [done, total]
        if progress is not None:
            progress(done, total, label)
    if components & {"mfx", "mbm", "images"}:
        export_parsed_result(
            parsed, state, str(out), list(formats),
            field_selection=selections,
            image_indices=image_indices if "images" in components else set(),
            image_names=image_names if "images" in components else None,
            on_conflict=conflict, progress=numeric_progress if progress is not None else None, outcomes=outcomes,
            check_cancelled=check_cancelled)
    if progress is not None and components & {"metadata", "mbm", "sequences", "search"}:
        progress(*last_progress, "Writing metadata and companions")
    used = set()
    for key, entry in entries:
        if check_cancelled is not None:
            check_cancelled()
        selection = selections[key]
        if not selection.get("checked", True):
            continue
        stem = unique_export_stem(entry_title(parsed, key, entry), used)
        attrs = native_metadata(entry)
        source = dict(source=str(parsed.get("msr") or ""), dataset_key=key,
                      dataset_name=entry_title(parsed, key, entry), did=entry.get("did"),
                      correction=copy.deepcopy(entry.get("drift_correction")))
        if "mbm" in components:
            meta = corrected_mbm_metadata(entry, entry.get("_mbm_meta")) or {}
            # Modern naming lives in the original source attributes.
            if not meta:
                meta = {"points_by_gri": attrs.get("grd/mbm/points", {}).get("points_by_gri", {}),
                        "used": attrs.get("mbm", {}).get("used", [])}
            if entry.get("_mbm") is not None or any(meta.values()):
                outcomes.append(write_json(out / f"{stem}_mbm_metadata.json",
                                           payload("mbm_metadata", meta, **source), conflict))
        if "sequences" in components:
            for number, sequence in enumerate(sequences_from_mfx_attrs(attrs.get("mfx", {})), 1):
                selected_sequences = (sequence_selection or {}).get(key)
                if selected_sequences is not None and number not in selected_sequences:
                    continue
                # Top-level Itr remains a reloadable vendor sequence document.
                document = dict(sequence.sequence)
                document["minflux_viewer_source"] = {**source, "thread": sequence.label,
                                                     "details": list(sequence.details)}
                outcomes.append(write_json(out / f"{stem}_sequence_{number}.json", document, conflict))
        if "metadata" in components:
            outcomes.append(write_json(out / f"{stem}_metadata.json",
                                       payload("source_metadata", attrs, **source), conflict))
        if "search" in components and entry.get("zroot") is not None:
            root = zarr2.open(entry["zroot"], mode="r")
            arrays = []
            root.visititems(lambda path, node: arrays.append((path, node))
                            if path.startswith("grd/search") and hasattr(node, "shape") else None)
            for path, node in arrays:
                def writer(target, array=node):
                    with target.open("wb") as stream:
                        np.save(stream, np.asarray(array), allow_pickle=False)
                outcomes.append(write_component(out / f"{stem}_{safe_export_stem(path)}.npy", writer, conflict))
    if "metadata" in components:
        from .metadata_tree import metadata_tree

        outcomes.append(write_json(out / "metadata_tree.json", payload("metadata_tree", metadata_tree(
            parsed, file_metadata=file_metadata(parsed), check_cancelled=check_cancelled),
            source=str(parsed.get("msr") or "")), conflict))
        outcomes.append(write_json(out / "source_metadata.json", payload("file_metadata", file_metadata(parsed),
                                    source=str(parsed.get("msr") or "")), conflict))
        manifest_path = out / "manifest.json"
        manifest_outcome = {"path": str(manifest_path), "status": "skipped"
                            if conflict == "skip" and manifest_path.exists() else "written"}
        outcomes.append(write_json(manifest_path, payload("manifest", {
            "components": sorted(components), "formats": list(formats),
            "datasets": [{"key": key, "name": entry_title(parsed, key, entry),
                          "raw_mfx_rows": len(entry["_mfx"]) if entry.get("_mfx") is not None else 0,
                          "mbm_points": len(entry["_mbm"]) if entry.get("_mbm") is not None else 0}
                         for key, entry in entries],
            "images": parsed.get("image_series") or [], "outputs": [*outcomes, manifest_outcome],
            "conflicts": "existing-path, no receipts"}, source=str(parsed.get("msr") or "")), conflict))
    return outcomes


class ConversionJob:
    """Mutable job configuration; convert captures a private snapshot."""

    def __init__(self):
        self._config = dict(schema=1, inputs=[], components=list(COMPONENTS),
                            formats=["zarr"], directory="", conflict="error",
                            continue_on_error=True, layout="per_file", overrides={})
        self._parsed = {}
        self._report = None

    @property
    def report(self):
        """Detached last execution report, including stopped and pending sources."""
        return copy.deepcopy(self._report)

    def add_file(self, path):
        self._config["inputs"].append(dict(path=str(Path(path).absolute()), folder=False))
        return self

    def add_folder(self, path, *, recursive=False):
        self._config["inputs"].append(dict(path=str(Path(path).absolute()), folder=True,
                                           recursive=bool(recursive)))
        return self

    def include(self, *components):
        requested = set(COMPONENTS) if components == ("all",) else set(components)
        if not requested or requested - set(COMPONENTS):
            raise ValueError(f"Choose all or components from {COMPONENTS}")
        self._config["components"] = sorted(requested)
        return self

    def output(self, *, data_format="zarr", directory, conflict="error",
               continue_on_error=True, layout="per_file"):
        formats = [data_format] if isinstance(data_format, str) else list(data_format)
        if not formats or set(formats) - set(FORMATS):
            raise ValueError(f"Choose formats from {FORMATS}")
        if conflict not in {"error", "skip", "overwrite"} or layout not in {"per_file", "mirror"}:
            raise ValueError("Invalid conflict policy or folder layout")
        directory = Path(os.path.expandvars(str(directory))).expanduser()
        if not directory.is_absolute():
            raise ValueError("Output directory must be absolute")
        self._config.update(formats=formats, directory=str(directory), conflict=conflict,
                            continue_on_error=bool(continue_on_error), layout=layout)
        return self

    def to_config(self):
        return copy.deepcopy(self._config)

    @classmethod
    def from_config(cls, config):
        if config.get("schema") != 1:
            raise ValueError("Unsupported MSR job schema")
        result = cls()
        for item in config.get("inputs", []):
            if item.get("folder"):
                result.add_folder(item["path"], recursive=item.get("recursive", False))
            else:
                result.add_file(item["path"])
                relative = Path(item.get("relative_parent", "."))
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError("Invalid output-relative folder")
                result._config["inputs"][-1]["relative_parent"] = str(relative)
                if item.get("input_root"):
                    result._config["inputs"][-1]["input_root"] = str(Path(item["input_root"]).resolve())
        result.include(*config.get("components", COMPONENTS))
        result.output(data_format=config["formats"], directory=config["directory"],
                      conflict=config.get("conflict", "error"),
                      continue_on_error=config.get("continue_on_error", True),
                      layout=config.get("layout", "per_file"))
        result._config["overrides"] = copy.deepcopy(config.get("overrides", {}))
        return result

    def plan(self):
        """Discover without parsing; stable paths shared by preview and execution."""
        config = self.to_config()
        destination = Path(config["directory"])
        if not config["directory"] or not destination.is_absolute():
            raise ValueError("Set an absolute output directory")
        found, seen, used, skipped = [], set(), set(), []
        for item in config["inputs"]:
            path = Path(item["path"])
            if is_link(path):
                raise ValueError(f"Linked input is not supported: {path}")
            if item["folder"]:
                if not path.is_dir():
                    raise NotADirectoryError(path)
                if destination.resolve().is_relative_to(path.resolve()):
                    raise ValueError("Output must be outside input folders")
                scan = scan_folder(path, MSR_READER_BATCH, depth=None if item.get("recursive") else 1)
                if scan.truncated:
                    raise ValueError(f"Folder entry limit exceeded: {path}")
                paths = scan.files
                skipped.extend(scan.skipped_summary())
            else:
                paths = [path]
            for source in paths:
                if source.suffix.lower() not in {".msr", ".obf"} or not source.is_file():
                    raise ValueError(f"Not an MSR/OBF file: {source}")
                resolved = source.resolve()
                if resolved in seen:
                    continue
                seen.add(resolved)
                stem = safe_export_stem(source.stem)
                if item["folder"] and config["layout"] == "mirror":
                    base = source.relative_to(path).parent / stem
                else:
                    base = (Path(item.get("relative_parent", ".")) / stem
                            if config["layout"] == "mirror" else Path(stem))
                target = destination / base
                if str(target).casefold() in used:
                    raise ValueError(f"Sources have colliding output names: {target}. Use separate destinations or a mirrored folder layout.")
                used.add(str(target).casefold())
                input_root = item.get("input_root")
                if input_root and destination.resolve().is_relative_to(Path(input_root).resolve()):
                    raise ValueError("Output must be outside input folders")
                if source.resolve().is_relative_to(target.resolve()):
                    raise ValueError("Output overlaps the source")
                found.append(dict(source=str(source), directory=str(target)))
                if len(found) > 100_000:
                    raise ValueError("MSR conversion source limit exceeded (100,000 files)")
        return {"files": found, "skipped": skipped}

    def convert(self, *, progress=None, check_cancelled=None):
        from .mbm_drift import apply_correction
        from .msr_parser import parse_general

        self._report = None
        config = self.to_config()
        prepare_export_output_dir(config["directory"])
        plan = ConversionJob.from_config(config).plan()
        with _ConversionRun(self, plan) as run:
            for index, item in enumerate(plan["files"]):
                run.current = {**item, "outputs": []}
                run.call(check_cancelled)
                source = Path(item["source"])
                run.call(progress, index, max(len(plan["files"]), 1), f"Reading {source.name}")
                override = config["overrides"].get(str(source), {})
                messages = []
                # Known format/I/O errors are per-source results; unexpected failures propagate.
                try:
                    revision = override.get("revision")
                    if revision is not None:
                        stat = source.stat()
                        if list(revision) != [stat.st_size, stat.st_mtime_ns]:
                            raise ValueError("Source changed; saved content selections and correction recipes were not applied. Reload the acquisition.")
                    parsed = self._parsed.get(str(source))
                    if parsed is not None:
                        revision = parsed.get("source_revision") or override.get("revision")
                        stat = source.stat()
                        if revision is not None and list(revision) != [stat.st_size, stat.st_mtime_ns]:
                            raise ValueError("Source changed; cached export refused. Reload the acquisition.")
                    if parsed is None:
                        parsed = parse_general(str(source), str(source.parent), log=messages.append)
                        recipes = override.get("corrections") or {}
                        if recipes:
                            stat = source.stat()
                            if override.get("revision") != [stat.st_size, stat.st_mtime_ns]:
                                raise ValueError("Source changed; correction replay refused")
                            if set(recipes) - {key for key, _entry in dataset_items(parsed)}:
                                raise ValueError("A corrected source entry is missing; correction replay refused")
                            for key, entry in dataset_items(parsed):
                                if key in recipes:
                                    apply_correction(entry["_mfx"], entry["_mbm"], **recipes[key])
                                    entry["drift_correction"] = copy.deepcopy(recipes[key])
                    if set(config["components"]) & {"mfx", "mbm", "sequences", "search"}:
                        validate_minflux_entries(parsed)
                    export_components(
                        parsed, item["directory"], config["formats"], config["components"],
                        fields=override.get("fields"), image_indices=override.get("images"),
                        image_names=override.get("image_names"), sequence_selection=override.get("sequences"),
                        conflict=config["conflict"], check_cancelled=lambda: run.call(check_cancelled),
                        outcomes=run.current["outputs"],
                        progress=(lambda done, total, label: run.call(progress,
                            index + done / max(total, 1e-9), max(len(plan["files"]), 1), f"{source.name} | {label}")))
                    run.current.update(status="completed", warnings=[str(line) for line in messages
                                       if "[warn]" in str(line).lower() or "could not" in str(line).lower()])
                except (OSError, ValueError, TypeError, KeyError, EOFError, RuntimeError) as exc:
                    if run.in_callback:
                        raise
                    run.current.update(status="failed", error=str(exc), parse_log=messages)
                    if not config["continue_on_error"]:
                        run.results.append(run.current)
                        run.current = None
                        raise
                run.results.append(run.current)
                run.current = None
            run.call(progress, max(len(plan["files"]), 1), max(len(plan["files"]), 1), "Conversion finished")
        return self.report


def job():
    return ConversionJob()
