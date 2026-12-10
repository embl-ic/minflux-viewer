"""Context-managed access to parsed MSR acquisitions without viewer registration."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np

from .acquisition import build_datasets
from .conversion import file_metadata, native_metadata, validate_minflux_entries
from .entry_identity import corrected_mbm_metadata, dataset_items, entry_label, entry_title


class Acquisition:
    def __init__(self, path):
        from .msr_parser import parse_general
        self.path = Path(path).absolute()
        messages = []
        self._parsed = parse_general(str(self.path), str(self.path.parent), log=messages.append)
        self.diagnostics = [str(line) for line in messages
                            if "[warn]" in str(line).lower() or "could not" in str(line).lower()]
        validate_minflux_entries(self._parsed)

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()

    def close(self):
        self._parsed = None

    def _entries(self):
        if self._parsed is None:
            raise RuntimeError("MSR acquisition is closed")
        return dataset_items(self._parsed)

    @property
    def entries(self):
        return [dict(key=key, name=entry_title(self._parsed, key, entry), did=entry.get("did"),
                     stack_index=entry.get("obf_stack_index"),
                     raw_rows=len(entry["_mfx"]) if entry.get("_mfx") is not None else 0)
                for key, entry in self._entries()]

    def _entry(self, ref):
        entries = self._entries()
        if isinstance(ref, int) and not isinstance(ref, bool):
            return entries[ref]
        matches = [(key, entry) for key, entry in entries if key == ref]
        if not matches:
            matches = [(key, entry) for key, entry in entries if entry_label(entry) == ref]
        if len(matches) != 1:
            raise ValueError(f"Choose one unambiguous dataset key from {self.entries}")
        return matches[0]

    def dataset(self, ref):
        key, _entry = self._entry(ref)
        return build_datasets(self._parsed, self.path, keys=[key], prefs={"data": {}})[0]

    def sequences(self, ref):
        from minflux_viewer.core.acquisition_sequence import sequences_from_mfx_attrs
        _key, entry = self._entry(ref)
        return [dict(label=source.label, sequence=copy.deepcopy(source.sequence),
                     details=list(source.details), detectors=list(getattr(source, "detectors", ())))
                for source in sequences_from_mfx_attrs(native_metadata(entry).get("mfx", {}), origin=str(self.path))]

    def mbm(self, ref):
        _key, entry = self._entry(ref)
        meta = corrected_mbm_metadata(entry, entry.get("_mbm_meta")) or {}
        attrs = native_metadata(entry)
        return {"points": np.array(entry["_mbm"], copy=True) if entry.get("_mbm") is not None else None,
                "points_by_gri": copy.deepcopy(meta.get("points_by_gri") or
                                               attrs.get("grd/mbm/points", {}).get("points_by_gri", {})),
                "used": list(meta.get("used") or attrs.get("mbm", {}).get("used", []))}

    def metadata(self, ref=None):
        if ref is None:
            self._entries()
            return file_metadata(self._parsed)
        _key, entry = self._entry(ref)
        return copy.deepcopy(native_metadata(entry))

    @property
    def images(self):
        self._entries()
        return copy.deepcopy(self._parsed.get("image_series") or [])

    def image(self, raw_index):
        """Return a lazy image source; the caller must close it separately."""
        from minflux_viewer.core.obf_image_source import ObfImageSource
        if raw_index not in {int(item["raw_index"]) for item in self.images}:
            raise ValueError("Not a viewable image series in this acquisition")
        return ObfImageSource(str(self.path), raw_stack_index=raw_index)
