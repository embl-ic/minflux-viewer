"""Shared observations between collected particles (analysis/particle_overlap.py)
and the source identity that decides them (core/particle_extract.source_identity)."""

from __future__ import annotations

import numpy as np
import pytest

from minflux_viewer.analysis.particle_overlap import describe, relation, source_overlap
from minflux_viewer.core.particle_extract import extract_particles, source_identity
from minflux_viewer.core.particle_set import ParticleData, load_particle_set, save_particle_set


def _dataset(seed=0, name="synth.mat", n=200, did="", date="", repeat_first=False):
    """A dataset of *n* localizations spread over [0, 1000] nm (two per trace);
    *repeat_first*: row 1 sits exactly where row 0 does."""
    from minflux_viewer.core.dataset import AttrStore, DataProp, FileInfo, MinfluxDataset

    rng = np.random.default_rng(seed)
    xy = rng.uniform(0, 1000, size=(n, 2))
    z = rng.normal(0, 20, n)
    if repeat_first:
        xy[1], z[1] = xy[0], z[0]
    attrs = AttrStore({"loc_x": xy[:, 0] * 1e-9, "loc_y": xy[:, 1] * 1e-9, "loc_z": z * 1e-9,
                       "tid": np.repeat(np.arange(n // 2), 2).astype(float),
                       "ftr": np.ones(n, bool)})
    prop = DataProp(num_loc=n, num_itr=1, num_dim=3, num_traces=n // 2,
                    trace_idx=np.zeros((n // 2, 2), int), num_loc_per_trace=np.full(n // 2, 2),
                    attr_names=["loc_x", "loc_y", "loc_z", "tid", "ftr"])
    ds = MinfluxDataset(file=FileInfo(name=name, folder="/tmp"), prop=prop, attr=attrs)
    if did:
        ds.metadata["msr_dataset_did"] = did
    if date:
        ds.metadata["acquisition_date"] = date
    return ds


def _box(x, y, w, h, name="b"):
    from minflux_viewer.core.roi import RoiRecord
    return RoiRecord.create("rectangle", {"bounds": [x, y, w, h], "angle": 0.0}, name=name)


def test_identity_is_the_data_not_the_name():
    a, a_again, b = _dataset(0), _dataset(0), _dataset(1)        # b: other data, same name
    ia, ia2, ib = source_identity(a), source_identity(a_again), source_identity(b)
    assert ia["fingerprint"] and ia["fingerprint"] == ia2["fingerprint"]    # reloaded
    assert ib["fingerprint"] != ia["fingerprint"]                          # same name
    assert ia["data_file"] == ib["data_file"] == "synth.mat"
    assert ia["n_rows"] == 200 and ia["row_view"] == ["last", True]


def test_overlapping_boxes_share_rows_and_form_one_group():
    ds = _dataset(0)
    p = extract_particles(ds, [_box(0, 0, 400, 400, "a"), _box(200, 200, 400, 400, "b"),
                               _box(700, 700, 250, 250, "c")])
    rep = source_overlap(p)
    rows = rep["rows"]
    assert rows[0].status == rows[1].status == "shared"
    assert rows[0].overlaps == [2] and rows[1].overlaps == [1]
    assert rows[2].status == "none" and rows[2].shared_locs == 0
    assert rows[0].group == rows[1].group != rows[2].group
    assert rep["exclude"] == {}
    # exact: the shared rows are those inside both boxes
    both = np.intersect1d(p[0].source_row, p[1].source_row)
    assert rows[0].shared_locs == both.size == rows[1].shared_locs


def test_the_same_box_twice_is_a_verified_duplicate_and_excluded():
    ds = _dataset(0)
    first = extract_particles(ds, [_box(0, 0, 400, 400, "a")])
    again = extract_particles(_dataset(0), [_box(0, 0, 400, 400, "a-again")])   # reloaded
    rep = source_overlap(first + again)
    assert rep["rows"][1].status == "duplicate" and rep["rows"][1].duplicate_of == 1
    assert rep["rows"][0].status == "shared"
    assert rep["exclude"] == {1: "duplicate of #1 (same observations)"}
    assert "1 duplicate(s) excluded" in describe(rep)


def test_same_observations_under_another_recipe_is_a_conflict_not_a_duplicate():
    ds = _dataset(0)
    a = extract_particles(ds, [_box(0, 0, 400, 400)])[0]
    b = extract_particles(ds, [_box(0, 0, 400, 400)])[0]
    b.meta["z_scaling_factor"] = 0.7
    rep = source_overlap([a, b])
    assert [r.status for r in rep["rows"]] == ["conflict", "conflict"]
    assert rep["exclude"] == {}
    # the same rows with other coordinates (e.g. another drift correction) also conflict
    c = extract_particles(ds, [_box(0, 0, 400, 400)])[0]
    c.points = c.points + np.where(np.arange(c.n_locs)[:, None] == 0, 5.0, 0.0)
    assert [r.status for r in source_overlap([a, c])["rows"]] == ["conflict", "conflict"]
    # a different box over the same rows only translates them: still a duplicate
    d = extract_particles(ds, [_box(0, 0, 400, 400)])[0]
    d.points = d.points + [3.0, -2.0, 1.0]
    assert source_overlap([a, d])["rows"][1].status == "duplicate"


def test_different_data_with_the_same_name_is_never_a_duplicate():
    """Rows of different data are not comparable even when the numbers match."""
    a = extract_particles(_dataset(0), [_box(0, 0, 1000, 1000)])[0]
    b = extract_particles(_dataset(1), [_box(0, 0, 1000, 1000)])[0]
    assert np.array_equal(a.source_row, b.source_row)               # same row numbers
    rep = source_overlap([a, b])
    assert rep["exclude"] == {}
    # no Imspector id or acquisition time: undecidable, so "unknown", never "none"
    assert [r.status for r in rep["rows"]] == ["unknown", "unknown"]


def test_different_acquisition_ids_decide_disjointness():
    uid_a, uid_b = "8f14e45f-ceea-467a-9575-8c4a2d6f1b3e", "{1c383cd3-0b7c-4c52-9f2e-6a4bbd39a0f1}"
    a = extract_particles(_dataset(0, did=uid_a), [_box(0, 0, 1000, 1000)])[0]
    b = extract_particles(_dataset(1, did=uid_b), [_box(0, 0, 1000, 1000)])[0]
    assert relation(a, b) == "different"
    assert [r.status for r in source_overlap([a, b])["rows"]] == ["none", "none"]
    c = extract_particles(_dataset(2, date="2026-01-01T10:00"), [_box(0, 0, 1000, 1000)])[0]
    d = extract_particles(_dataset(3, date="2026-01-02T10:00"), [_box(0, 0, 1000, 1000)])[0]
    assert relation(c, d) == "different"


def test_an_element_reference_is_not_an_acquisition_id():
    """Older files carry e.g. ``mfxdta:4`` in place of a UUID; it repeats across
    files, so neither equal nor different values decide anything."""
    a = extract_particles(_dataset(0, did="mfxdta:4"), [_box(0, 0, 1000, 1000)])[0]
    b = extract_particles(_dataset(1, did="mfxdta:3"), [_box(0, 0, 1000, 1000)])[0]
    c = extract_particles(_dataset(2, did="mfxdta:4"), [_box(0, 0, 1000, 1000)])[0]
    assert relation(a, b) == relation(a, c) == "uncertain"


def test_identity_survives_a_particle_set_round_trip(tmp_path):
    ds = _dataset(0)
    parts = extract_particles(ds, [_box(0, 0, 400, 400), _box(200, 200, 400, 400)])
    path = tmp_path / "set.h5"
    save_particle_set(path, parts, content="loc_tid")     # even the smallest content keeps it
    back = load_particle_set(path)
    for a, b in zip(parts, back):
        np.testing.assert_array_equal(a.source_row, b.source_row)
        assert b.meta["source_identity"] == a.meta["source_identity"]
    # a reloaded set is recognised as the same observations as a fresh crop
    fresh = extract_particles(_dataset(0), [_box(0, 0, 400, 400)])
    rep = source_overlap(back + fresh)
    assert rep["rows"][2].status == "duplicate" and rep["rows"][2].duplicate_of == 1


def _legacy(p):
    """What a version-1 particle set gives: no rows, no identity."""
    meta = {k: v for k, v in p.meta.items() if k != "source_identity"}
    return ParticleData(points=p.points, tid=p.tid, loc=p.loc, meta=meta, source=p.source)


def test_legacy_particles_are_unknown_or_candidates_never_duplicates(tmp_path):
    ds = _dataset(0)
    a, b = extract_particles(ds, [_box(0, 0, 400, 400), _box(600, 600, 300, 300)])
    rep = source_overlap([_legacy(a), _legacy(a), _legacy(b)])
    rows = rep["rows"]
    assert rows[0].status == rows[1].status == "candidate"      # coordinates match
    assert rows[0].candidates == [2] and rows[0].group == rows[1].group
    assert rows[2].status == "unknown"                          # undecidable, nothing found
    assert rep["exclude"] == {}                                 # never excluded on coordinates
    # a version-1 file loads without identity
    import h5py
    path = tmp_path / "v1.h5"
    save_particle_set(path, [a])
    with h5py.File(path, "a") as f:
        del f["localizations/source_row"]
        del f["particles/source_identity"]
        f.attrs["version"] = 1
    old = load_particle_set(path)[0]
    assert old.source_row is None and "source_identity" not in old.meta


def test_identical_coordinates_on_different_rows_stay_distinct():
    """Multiplicity: two localizations at the same position are two observations."""
    ds = _dataset(0, n=40, repeat_first=True)
    p = extract_particles(ds, [_box(0, 0, 1000, 1000)])[0]
    q = ParticleData(points=p.points[1:2], tid=p.tid[1:2], loc=p.loc[1:2], meta=dict(p.meta),
                     source_row=p.source_row[1:2])
    r = ParticleData(points=p.points[0:1], tid=p.tid[0:1], loc=p.loc[0:1], meta=dict(p.meta),
                     source_row=p.source_row[0:1])
    assert np.array_equal(q.loc, r.loc)
    rep = source_overlap([q, r])
    assert [row.status for row in rep["rows"]] == ["none", "none"]


def test_malformed_stored_identity_is_an_error_not_unknown(tmp_path):
    import h5py
    ds = _dataset(0)
    path = tmp_path / "bad.h5"
    save_particle_set(path, extract_particles(ds, [_box(0, 0, 400, 400)]))
    with h5py.File(path, "a") as f:
        del f["particles/source_identity"]
        f["particles"].create_dataset("source_identity", data=np.array(["[1, 2]"], dtype=object),
                                      dtype=h5py.string_dtype())
    with pytest.raises(ValueError, match="JSON object"):
        load_particle_set(path)
