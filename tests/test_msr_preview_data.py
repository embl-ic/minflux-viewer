"""QC sampling cannot decode full datasets or expand structured records."""
import json

import numpy as np
import pytest

from minflux_viewer.plugins.msr_reader.preview_data import (
    MAX_BYTES,
    MAX_COLUMNS,
    MAX_ROWS,
    metadata_sample,
    prepare_array,
)
from minflux_viewer.utils import zarr2


def test_region_reads_only_intersecting_chunks(monkeypatch):
    store = {}
    src = np.arange(10000)
    zarr2.open(store, mode="w").create_array("mfx", src, chunk=100)
    arr = zarr2.open(store)["mfx"]
    seen = []
    original = arr._store.get
    def get(key):
        seen.append(key)
        return original(key)
    monkeypatch.setattr(arr._store, "get", get)
    monkeypatch.setattr(zarr2.Array, "_read_all", lambda _self: pytest.fail("Full array read"))
    np.testing.assert_array_equal(arr.read_region((slice(95, 105),)), src[95:105])
    assert seen == ["mfx/0", "mfx/1"]


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("separator", [".", "/"])
def test_region_edges_fill_multidimensional_and_order(order, separator):
    shape, chunks = (5, 7), (3, 4)
    values = np.arange(35).reshape(shape)
    store = {"a/.zarray": json.dumps(dict(zarr_format=2, shape=shape, chunks=chunks,
             dtype="<i8", order=order, dimension_separator=separator, fill_value=-7,
             compressor=None, filters=None)).encode()}
    expected = values.copy()
    for row in range(2):
        for col in range(2):
            selection = (slice(row * 3, min((row+1)*3, 5)), slice(col*4, min((col+1)*4, 7)))
            if (row, col) == (1, 1):
                expected[selection] = -7
                continue
            block = np.full(chunks, -7, dtype="<i8")
            part = values[selection]
            block[:part.shape[0], :part.shape[1]] = part
            store["a/" + separator.join(map(str, (row, col)))] = block.tobytes(order=order)
    arr = zarr2.open(store)["a"]
    np.testing.assert_array_equal(arr.read_region((slice(2, 5), slice(3, 7))), expected[2:5, 3:7])


def test_region_budget_refuses_large_chunk_before_decoding(monkeypatch):
    store = {}
    zarr2.open(store, mode="w").create_array("a", np.arange(100), chunk=100)
    monkeypatch.setattr(zarr2.Array, "_decode_chunk", lambda *_a: pytest.fail("Decoded oversized chunk"))
    with pytest.raises(ValueError, match="memory limit"):
        zarr2.open(store)["a"].read_region((slice(0, 1),), max_decode_bytes=10)


def test_region_cancelled_before_chunk_read():
    store = {}
    zarr2.open(store, mode="w")["a"] = np.arange(100)
    def stop():
        raise InterruptedError("stopped")
    with pytest.raises(InterruptedError, match="stopped"):
        zarr2.open(store)["a"].read_region((slice(0, 1),), check_cancelled=stop)


def test_region_limits_total_decoding_and_chunk_count(monkeypatch):
    store = {}
    zarr2.open(store, mode="w").create_array("a", np.arange(100), chunk=10)
    monkeypatch.setattr(zarr2.Array, "_decode_chunk", lambda *_a: pytest.fail("Decoded beyond budget"))
    arr = zarr2.open(store)["a"]
    with pytest.raises(ValueError, match="memory limit"):
        arr.read_region((slice(9, 11),), max_decode_bytes=100)
    with pytest.raises(ValueError, match="Too many chunks"):
        arr.read_region((slice(0, 21),), max_chunks=2)


@pytest.mark.parametrize("value", [np.array(7), np.empty((0, 3))])
def test_region_scalar_and_empty(value):
    store = {}
    zarr2.open(store, mode="w")["a"] = value
    if value.ndim == 0:
        meta = json.loads(store["a/.zarray"])
        meta.update(shape=[], chunks=[])
        store["a/.zarray"] = json.dumps(meta).encode()
    arr = zarr2.open(store)["a"]
    slices = tuple(slice(None) for _ in value.shape)
    np.testing.assert_array_equal(arr.read_region(slices), value)


def test_uncached_preview_does_not_read_full_array(monkeypatch):
    store = {}
    src = np.zeros(10000, dtype=[("loc", "f8", (3,)), ("tid", "i8")])
    src["tid"] = np.arange(10000)
    zarr2.open(store, mode="w").create_array("mfx", src, chunk=100)
    monkeypatch.setattr(zarr2.Array, "_read_all", lambda _self: pytest.fail("Full array read"))
    result = prepare_array(store, "mfx/tid", rows=100)
    np.testing.assert_array_equal(result["data"], np.arange(100))
    with pytest.raises(ValueError, match="structured record"):
        prepare_array(store, "mfx", rows=None, plot=True)


def test_cached_nested_fields_preserve_values_and_bound_shapes():
    dtype = [("itr", [("loc", "f8", (3,)), ("eco", "i4")], (11,))]
    src = np.zeros(5000, dtype=dtype)
    src["itr"]["loc"] = 42
    result = prepare_array(None, "mfx/itr/loc", cached=src, cached_path="mfx", rows=None)
    assert result["data"].shape == (MAX_ROWS, 11, 3)
    assert np.shares_memory(result["data"], src)
    assert np.all(result["data"] == 42)
    plotted = prepare_array(None, "mfx/itr/loc", cached=src, cached_path="mfx", rows=None, plot=True)
    assert plotted["data"].shape[0] <= MAX_ROWS
    assert plotted["data"].shape[1] <= 8
    assert plotted["data"].nbytes <= MAX_BYTES


def test_numeric_array_wide_preview_is_bounded():
    src = np.zeros((3000, 1000))
    result = prepare_array(None, "a", cached=src, cached_path="a", rows=1_000_000)
    assert result["data"].shape == (MAX_ROWS, MAX_COLUMNS)


def test_metadata_budget_does_not_walk_whole_container():
    class GuardedList(list):
        def __iter__(self):
            for index in range(1_000_000):
                assert index <= 4000, "Walked every metadata item"
                yield "x" * 10000
    src = {"large": GuardedList(), "normal": "retained in source"}
    preview, limited = metadata_sample(src)
    assert limited and len(json.dumps(preview)) < 1_100_000
    assert src["normal"] == "retained in source"


def test_deep_metadata_is_bounded_without_recursion_error():
    src = {}
    child = src
    for _ in range(5000):
        child["node"] = {}
        child = child["node"]
    preview, limited = metadata_sample(src)
    assert limited and len(json.dumps(preview)) < 1000
