"""MSR source-entry identity, provenance, image-export safety and correction replay.

A ``.msr`` can hold two datasets under one label: a run and its aggregated
companion share a DID, and the label comes from the DID. Everything that used
to look arrays up by that label could hand one dataset's localizations, beads
or bead names to the other. Inside one parse an entry is now addressed by its
OBF stack (``obf:<n>``); labels are only what the user reads.

These tests build parses the way ``GeneralMSRParser`` does -- per-entry
``_mfx``/``_mbm``/``_mbm_meta`` plus the parser's name-keyed maps, in which the
last same-named entry wins -- so a lookup that still goes through a label
returns the wrong array and fails here.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from minflux_viewer.core.mbm_schema import POINTS_DTYPE
from minflux_viewer.msr.entry_identity import (
    dataset_items,
    entry_component,
    entry_selection,
    stamp_source,
)
from minflux_viewer.msr.mbm_drift import apply_correction, corrected_loc
from minflux_viewer.msr.session import state_namespace_for
from minflux_viewer.msr.session_alignment import AlignmentSession
from minflux_viewer.msr.session_export import (
    _image_export_targets,
    existing_export_targets,
    export_image_series,
    export_parsed_result,
)

# ---------------------------------------------------------------------------
# Synthetic parses shaped like GeneralMSRParser's
# ---------------------------------------------------------------------------


def _mfx(n: int, *, seed: int) -> np.ndarray:
    """A flat m2410 table whose ``loc`` is ``lnc`` plus a 50 nm online offset."""
    rng = np.random.default_rng(seed)
    dt = np.dtype([
        ("vld", "?"), ("fnl", "?"), ("tid", "<i4"), ("itr", "<i4"),
        ("tim", "<f8"), ("loc", "<f8", (3,)), ("lnc", "<f8", (3,)),
        ("efo", "<f4"), ("cfr", "<f4"), ("dcr", "<f4", (2,)), ("eco", "<i4"),
    ])
    mfx = np.zeros(n, dtype=dt)
    mfx["vld"] = True
    mfx["fnl"] = True
    mfx["tid"] = np.arange(n) // 4
    mfx["tim"] = np.linspace(0.0, 10.0, n)
    mfx["lnc"] = rng.normal(0.0, 1e-7, (n, 3))
    mfx["loc"] = mfx["lnc"] + 5e-8
    mfx["efo"] = rng.random(n) * 1e5
    mfx["cfr"] = rng.random(n)
    mfx["dcr"] = rng.random((n, 2))
    mfx["eco"] = rng.integers(10, 300, n)
    return mfx


def _beads(gris, *, seed: int, n: int = 60) -> np.ndarray:
    """MBM points for *gris*, each drifting linearly over 0-10 s."""
    rng = np.random.default_rng(seed)
    out = np.zeros(len(gris) * n, dtype=POINTS_DTYPE)
    t = np.linspace(0.0, 10.0, n)
    for i, gri in enumerate(gris):
        rows = slice(i * n, (i + 1) * n)
        out["gri"][rows] = gri
        out["tim"][rows] = t
        drift = np.outer(t, [2e-9, -1e-9, 0.5e-9]) * (1.0 + 0.2 * i)
        out["xyz"][rows] = rng.normal(0.0, 1e-6, 3) + drift
        out["str"][rows] = 1.0
    return out


def _group(store: dict, path: str, attrs: dict | None = None) -> None:
    prefix = f"{path}/" if path else ""
    store[prefix + ".zgroup"] = json.dumps({"zarr_format": 2}).encode()
    if attrs is not None:
        store[prefix + ".zattrs"] = json.dumps(attrs).encode()


def _store(*, points_by_gri: dict | None = None, used: list | None = None) -> dict:
    """An in-memory vendor store carrying only the bead-naming attrs."""
    store: dict = {}
    _group(store, "")
    _group(store, "mfx", {})
    if points_by_gri is not None or used is not None:
        _group(store, "grd")
        _group(store, "grd/mbm")
        _group(store, "grd/mbm/points", {"points_by_gri": points_by_gri or {}})
        _group(store, "mbm", {"used": used or []})
    return store


def _entry(stack, label, *, did="did-1", mfx=None, mbm=None, mbm_meta=None,
           zroot=None) -> dict:
    return {
        "did": did, "obf_stack_index": stack, "display_name": label,
        "zroot": zroot if zroot is not None else _store(), "fields": [],
        "source_format": "obf / mfxdta", "mfxdta_version": 3,
        "_mfx": mfx, "_mbm": mbm, "_mbm_meta": mbm_meta,
    }


def _parsed(entries, *, msr="x.msr", image_series=()) -> dict:
    """The parse result, with the parser's own name-keyed maps (last wins)."""
    return {
        "mode": "modern", "msr": msr, "datasets": list(entries),
        "mfx_map": {e["display_name"]: e["_mfx"] for e in entries if e["_mfx"] is not None},
        "mbm_map": {e["display_name"]: e["_mbm"] for e in entries if e["_mbm"] is not None},
        "mbm_meta_map": {e["display_name"]: e["_mbm_meta"] for e in entries if e["_mbm_meta"]},
        "image_series": [dict(s) for s in image_series],
    }


def _legacy_meta(names: dict[int, str], used: list[str]) -> dict:
    return {"points_by_gri": {str(g): {"name": n, "gri": g} for g, n in names.items()},
            "used": list(used)}


def _run_and_companion() -> tuple[dict, dict, dict]:
    """Two entries under one label and DID, different in every array."""
    run = _entry(3, "run", mfx=_mfx(400, seed=1), mbm=_beads([12, 15], seed=2),
                 mbm_meta=_legacy_meta({12: "R113", 15: "R200"}, ["R113", "R200"]))
    companion = _entry(7, "run", mfx=_mfx(90, seed=3), mbm=_beads([21], seed=4),
                       mbm_meta=_legacy_meta({21: "R9"}, ["R9"]))
    return _parsed([run, companion]), run, companion


# ---------------------------------------------------------------------------
# Identity
# ---------------------------------------------------------------------------


def test_stack_locators_are_the_keys_and_labels_stay_display_names():
    parsed, run, companion = _run_and_companion()
    assert dataset_items(parsed) == [("obf:3", run), ("obf:7", companion)]


def test_entries_without_a_locator_keep_unique_labels_and_split_repeated_ones():
    """Older/synthetic parses carry no stack index: a unique label is still its
    key (compatible with selections written before), a repeated one is not."""
    a = _entry(None, "red")
    b = _entry(None, "dup")
    c = _entry(None, "dup")
    keys = [key for key, _ in dataset_items(_parsed([a, b, c]))]
    assert keys[0] == "red"
    assert len(set(keys)) == 3 and "dup" not in keys


def test_a_repeated_stack_locator_is_refused():
    with pytest.raises(ValueError, match="Repeated MSR dataset identity"):
        dataset_items(_parsed([_entry(3, "a"), _entry(3, "b")]))


def test_same_label_entries_resolve_to_their_own_arrays():
    parsed, run, companion = _run_and_companion()
    # The parser's name-keyed map kept only the companion.
    assert parsed["mfx_map"]["run"] is companion["_mfx"]

    state = state_namespace_for(parsed)
    assert state.mfx_map["obf:3"] is run["_mfx"]
    assert state.mfx_map["obf:7"] is companion["_mfx"]
    assert state.mbm_map["obf:3"] is run["_mbm"]
    assert state.mbm_meta_map["obf:3"] == run["_mbm_meta"]
    assert state.mbm_meta_map["obf:7"] == companion["_mbm_meta"]


def test_an_explicitly_absent_component_is_not_borrowed_by_label():
    """A modern entry has ``_mbm_meta: None``; the companion's legacy metadata
    under the same label must not be handed to it."""
    first = _entry(1, "run", mfx=_mfx(20, seed=1), mbm_meta=None)
    second = _entry(2, "run", mfx=_mfx(20, seed=2),
                    mbm_meta=_legacy_meta({4: "R4"}, ["R4"]))
    parsed = _parsed([first, second])
    assert entry_component(parsed, "obf:1", first, "_mbm_meta",
                           parsed["mbm_meta_map"]) is None


def test_a_label_keyed_selection_is_refused_when_the_label_repeats():
    parsed, run, companion = _run_and_companion()
    with pytest.raises(ValueError, match="Ambiguous"):
        entry_selection(parsed, "obf:3", run, {"run": {"checked": False}})
    # Keyed by stack, one of the two is addressed and the other is not.
    selection = {"obf:7": {"checked": False, "mfx": None, "mbm": None}}
    assert entry_selection(parsed, "obf:7", companion, selection)["checked"] is False
    assert entry_selection(parsed, "obf:3", run, selection)["checked"] is True


# ---------------------------------------------------------------------------
# Export, alignment and opening use each entry's own data
# ---------------------------------------------------------------------------


def test_export_writes_each_same_label_entry_from_its_own_arrays(tmp_path):
    parsed, run, companion = _run_and_companion()
    export_parsed_result(parsed, state_namespace_for(parsed), str(tmp_path), ["npy"],
                         image_indices=set())
    mfx_rows = sorted(np.load(p).shape[0] for p in tmp_path.glob("*_mfx.npy"))
    mbm_gris = sorted(tuple(np.unique(np.load(p)["gri"])) for p in tmp_path.glob("*_mbm.npy"))
    assert mfx_rows == [90, 400]
    assert mbm_gris == [(12, 15), (21,)]


def test_export_passes_each_entry_its_own_bead_metadata(tmp_path, monkeypatch):
    """``mbm_meta`` used to come from the label-keyed map, so both entries
    were exported with the companion's bead names."""
    parsed, run, companion = _run_and_companion()
    seen: dict[int, dict] = {}

    def capture(out_dir, base_name, formats, mfx, mbm, log=print, **kwargs):
        seen[len(mfx)] = kwargs["mbm_meta"]
        return []

    monkeypatch.setattr("minflux_viewer.msr.export.export_arrays", capture)
    export_parsed_result(parsed, state_namespace_for(parsed), str(tmp_path), ["npy"],
                         image_indices=set())
    assert seen[400] == run["_mbm_meta"]
    assert seen[90] == companion["_mbm_meta"]


def test_alignment_resolves_beads_and_names_per_entry():
    parsed, run, companion = _run_and_companion()
    session = AlignmentSession(parsed, state_namespace_for(parsed), log=lambda _m: None)
    assert session._viewer_selected_dataset_names({"obf:3": None, "obf:7": None}) == [
        "obf:3", "obf:7"]
    assert session._viewer_zroot_for_dataset_name("obf:3") is run["zroot"]
    assert session._aligned_mbm_points("obf:3") is run["_mbm"]
    assert session._aligned_mbm_points("obf:7") is companion["_mbm"]
    pbg, used = session._mbm_naming_metadata("obf:3", run["zroot"])
    assert used == ["R113", "R200"]
    assert {info["name"] for info in pbg.values()} == {"R113", "R200"}


def test_saved_file_restore_keeps_translated_legacy_bead_metadata():
    """A saved application file restored directly must carry the same bead
    naming and used list as the same entry opened through the reader."""
    from minflux_viewer.msr.quick_open import datasets_from_parsed
    from minflux_viewer.msr.viewer_import import build_viewer_dataset

    meta = _legacy_meta({12: "R113", 15: "R200"}, ["R200"])
    entry = _entry(5, "run", mfx=_mfx(120, seed=8), mbm=_beads([12, 15], seed=9),
                   mbm_meta=meta)
    parsed = _parsed([entry])

    (direct,) = datasets_from_parsed(parsed, Path("x.msr"))
    assert direct.metadata["mbm_points_by_gri"] == meta["points_by_gri"]
    assert direct.metadata["mbm_used"] == ["R200"]

    session = AlignmentSession(parsed, state_namespace_for(parsed), log=lambda _m: None)
    pbg, used = session._mbm_naming_metadata("obf:5", entry["zroot"])
    job = {"key": "obf:5", "entry": entry, "mfx": entry["_mfx"], "field_sel": None,
           "display_name": "x.msr | run", "mbm_points": entry["_mbm"],
           "mbm_points_by_gri": pbg, "mbm_used": used, "transform": None}
    via_reader = build_viewer_dataset(job, msr_path=Path("x.msr"), prefs={"data": {}},
                                      logs=[], progress=lambda _f: None, overlay=None,
                                      n_datasets_total=1)
    for key in ("mbm_points_by_gri", "mbm_used", "msr_dataset_stack_index"):
        assert direct.metadata[key] == via_reader.metadata[key], key


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------


def test_provenance_records_the_stack_and_the_source_revision(tmp_path):
    source = tmp_path / "acquisition.obf"
    source.write_bytes(b"OMAS_BF\n\xff\xff" + b"\0" * 32)
    ds = SimpleNamespace(metadata={})
    stamp_source(ds, entry=_entry(4, "run", did="d-9"), msr_path=source, key="obf:4")
    stat = os.stat(source)
    assert ds.metadata["msr_source_path"] == str(source)
    assert ds.metadata["msr_dataset_stack_index"] == 4
    assert ds.metadata["msr_dataset_did"] == "d-9"
    assert ds.metadata["msr_dataset_name"] == "run"
    assert ds.metadata["msr_source_size"] == stat.st_size
    assert ds.metadata["msr_source_mtime_ns"] == stat.st_mtime_ns


def test_provenance_claims_no_revision_for_a_missing_source(tmp_path):
    ds = SimpleNamespace(metadata={})
    stamp_source(ds, entry=_entry(None, "run"), msr_path=tmp_path / "gone.msr", key="run")
    assert "msr_source_size" not in ds.metadata
    assert "msr_source_mtime_ns" not in ds.metadata
    assert "msr_dataset_stack_index" not in ds.metadata


# ---------------------------------------------------------------------------
# Drift-correction replay
# ---------------------------------------------------------------------------


def test_a_centroid_correction_replays_exactly_from_its_resolved_offset():
    """The centroid reference depends on the CURRENT ``loc``. After an earlier
    correction with another reference, replaying only the mode on a fresh read
    gives different coordinates; replaying the resolved offset does not."""
    mfx = _mfx(300, seed=5)
    beads = _beads([12, 15], seed=6)
    pristine = mfx.copy()

    apply_correction(mfx, beads, [12, 15], reference="start")
    recipe = apply_correction(mfx, beads, [15, 12], reference="centroid")
    corrected = np.array(mfx["loc"])
    assert recipe["gris"] == [12, 15]
    assert recipe["reference"] == "centroid"
    assert len(recipe["reference_offset"]) == 3

    stored = json.loads(json.dumps(recipe))          # as provenance travels
    fresh = pristine.copy()
    replayed = corrected_loc(fresh, beads, stored["gris"],
                             smooth_samples=stored["smooth_samples"],
                             reference=stored["reference"],
                             reference_offset=stored["reference_offset"])
    assert np.array_equal(replayed, corrected)

    mode_only = corrected_loc(pristine.copy(), beads, stored["gris"],
                              smooth_samples=stored["smooth_samples"], reference="centroid")
    assert not np.allclose(mode_only, corrected)

    again = pristine.copy()
    apply_correction(again, beads, stored["gris"], smooth_samples=stored["smooth_samples"],
                     reference=stored["reference"],
                     reference_offset=stored["reference_offset"])
    assert np.array_equal(again["loc"], corrected)


@pytest.mark.parametrize("offset", [[0.0, 0.0], [0.0, float("nan"), 0.0], "x"])
def test_a_replay_offset_must_be_three_finite_metres(offset):
    mfx = _mfx(40, seed=1)
    with pytest.raises(ValueError):
        corrected_loc(mfx, _beads([12], seed=2), [12], reference_offset=offset)


# ---------------------------------------------------------------------------
# Image export
# ---------------------------------------------------------------------------


def _stack(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 4000, (3, 16, 20), dtype=np.uint16)


def _write_tif(path: Path, data: np.ndarray) -> Path:
    import tifffile

    tifffile.imwrite(str(path), data, ome=True, metadata={"axes": "ZYX"})
    return path


@pytest.fixture
def obf_images(tmp_path, monkeypatch):
    """Substitute the OBF stack reader with TIFF-backed stacks, by raw index.

    ``fail_from[raw]`` makes that stack fail from its n-th plane read on; the
    exporter reads the first plane once before the pages, so 3 fails after the
    writer has started."""
    from minflux_viewer.core import obf_image_source
    from minflux_viewer.core.tiff_source import TiffImageSource

    sources_dir = tmp_path / "sources"
    sources_dir.mkdir()
    pixels: dict[int, np.ndarray] = {}
    paths: dict[int, Path] = {}
    fail_from: dict[int, int] = {}

    def add(raw: int, seed: int) -> np.ndarray:
        pixels[raw] = _stack(seed)
        paths[raw] = _write_tif(sources_dir / f"stack{raw}.tif", pixels[raw])
        return pixels[raw]

    class Source(TiffImageSource):
        def __init__(self, path, *, raw_stack_index=None, series_index=0):
            if raw_stack_index not in paths:
                raise RuntimeError(f"cannot read stack {raw_stack_index}")
            super().__init__(paths[raw_stack_index])
            self._raw = raw_stack_index
            self._reads = 0

        def read_plane(self, *args, **kwargs):
            self._reads += 1
            if self._reads >= fail_from.get(self._raw, 1 << 30):
                raise RuntimeError("stack read failed part way")
            return super().read_plane(*args, **kwargs)

    monkeypatch.setattr(obf_image_source, "ObfImageSource", Source)
    return SimpleNamespace(add=add, pixels=pixels, fail_from=fail_from)


def _series(raw: int, name: str) -> dict:
    return {"raw_index": raw, "name": name, "shape_str": "3 x 16 x 20", "dtype": "uint16"}


def test_image_export_refuses_an_existing_target_by_default(tmp_path, obf_images):
    obf_images.add(4, seed=1)
    out = tmp_path / "out"
    out.mkdir()
    target = out / "Ch1 {1}.tif"
    target.write_bytes(b"earlier export")
    with pytest.raises(FileExistsError):
        export_image_series(str(out), "x.msr", [_series(4, "Ch1 {1}")])
    assert target.read_bytes() == b"earlier export"


def test_image_export_skip_keeps_the_existing_target_and_says_so(tmp_path, obf_images):
    obf_images.add(4, seed=1)
    out = tmp_path / "out"
    out.mkdir()
    target = out / "Ch1 {1}.tif"
    target.write_bytes(b"earlier export")
    outcomes = export_image_series(str(out), "x.msr", [_series(4, "Ch1 {1}")],
                                   on_conflict="skip")
    assert outcomes == [{"raw_index": 4, "path": str(target), "status": "skipped"}]
    assert target.read_bytes() == b"earlier export"


def test_image_export_overwrite_writes_the_source_pixels(tmp_path, obf_images):
    import tifffile

    pixels = obf_images.add(4, seed=1)
    out = tmp_path / "out"
    out.mkdir()
    target = out / "Ch1 {1}.tif"
    target.write_bytes(b"earlier export")
    outcomes = export_image_series(str(out), "x.msr", [_series(4, "Ch1 {1}")],
                                   on_conflict="overwrite")
    assert [o["status"] for o in outcomes] == ["written"]
    assert np.array_equal(tifffile.imread(str(target)), pixels)


def test_a_failed_image_write_keeps_the_original_and_leaves_no_stage(tmp_path, obf_images):
    obf_images.add(4, seed=1)
    obf_images.fail_from[4] = 3
    out = tmp_path / "out"
    out.mkdir()
    target = out / "Ch1 {1}.tif"
    target.write_bytes(b"earlier export")
    with pytest.raises(RuntimeError, match="part way"):
        export_image_series(str(out), "x.msr", [_series(4, "Ch1 {1}")],
                            on_conflict="overwrite")
    assert target.read_bytes() == b"earlier export"
    assert sorted(p.name for p in out.iterdir()) == ["Ch1 {1}.tif"]


def test_the_preflight_lists_exactly_the_image_targets_the_export_writes(tmp_path, obf_images):
    """Two stacks share a label; the second gets its raw index. The question
    asked before an export must name the files the export would then touch."""
    obf_images.add(4, seed=1)
    obf_images.add(9, seed=2)
    out = tmp_path / "out"
    out.mkdir()
    parsed = _parsed([], image_series=[_series(4, "Ch1 {1}"), _series(9, "Ch1 {1}")])
    planned = [target for _entry_, target in
               _image_export_targets(out, [_series(4, "Ch1 {1}"), _series(9, "Ch1 {1}")])]
    assert [p.name for p in planned] == ["Ch1 {1}.tif", "Ch1 {1}_9.tif"]

    planned[1].write_bytes(b"earlier export")
    state = state_namespace_for(parsed)
    assert existing_export_targets(parsed, state, str(out), ["npy"],
                                   image_indices=None) == [planned[1]]

    export_parsed_result(parsed, state, str(out), ["npy"], image_indices=None,
                         on_conflict="skip")
    assert sorted(p.name for p in out.iterdir()) == sorted(p.name for p in planned)
    assert planned[1].read_bytes() == b"earlier export"


def test_an_image_failure_reaches_the_caller_of_the_export(tmp_path, obf_images):
    """A batch records a source as failed only if the export raises."""
    parsed = _parsed([], image_series=[_series(11, "overview")])   # unreadable stack
    with pytest.raises(RuntimeError, match="cannot read stack 11"):
        export_parsed_result(parsed, state_namespace_for(parsed), str(tmp_path / "out"),
                             ["npy"], image_indices=None)


def test_labels_differing_only_in_case_get_distinct_files_on_every_platform(tmp_path):
    planned = _image_export_targets(tmp_path, [_series(1, "Ch1"), _series(2, "ch1")])
    names = [target.name.casefold() for _entry_, target in planned]
    assert len(set(names)) == 2


# ---------------------------------------------------------------------------
# Bead names and choices after a correction
# ---------------------------------------------------------------------------


def _corrected_modern_entry() -> tuple[dict, dict]:
    """A modern entry (no translated ``_mbm_meta``; names live in its store)
    after a reader drift correction that used bead 12 only."""
    store = _store(points_by_gri={"12": {"gri": 12, "name": "R113"},
                                  "15": {"gri": 15, "name": "R200"}},
                   used=["R113", "R200"])
    entry = _entry(2, "run", mfx=_mfx(200, seed=1), mbm=_beads([12, 15], seed=2),
                   mbm_meta=None, zroot=store)
    entry["drift_correction"] = {"gris": [12], "smooth_samples": 1.0,
                                 "reference": "start", "reference_offset": [0.0, 0.0, 0.0]}
    return _parsed([entry]), entry


def test_a_correction_keeps_the_recorded_bead_names():
    parsed, entry = _corrected_modern_entry()
    session = AlignmentSession(parsed, state_namespace_for(parsed), log=lambda _m: None)
    pbg, used = session._mbm_naming_metadata("obf:2", entry["zroot"])
    assert used == ["R113"]
    assert {info["name"] for info in pbg.values()} == {"R113", "R200"}


def test_show_beads_drift_still_offers_beads_a_correction_left_out():
    from minflux_viewer.plugins.msr_reader.beads_drift import gather_msr_bead_drift

    parsed, entry = _corrected_modern_entry()
    state = state_namespace_for(parsed)
    (gathered,) = gather_msr_bead_drift(parsed["datasets"], state.mbm_map,
                                        meta_map=state.mbm_meta_map)
    assert {str(b.get("rid") or b.get("name")) for b in gathered["beads"]} == {"R113", "R200"}
