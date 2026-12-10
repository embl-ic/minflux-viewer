"""Actual iteration IDs, validity and vector components survive bounded native QC."""
import numpy as np
import pytest

from minflux_viewer.plugins.msr_reader.preview_data import prepare_array
from minflux_viewer.utils import zarr2


def nested():
    array = np.zeros(12, dtype=[("vld", "?"), ("itr", [("itr", "i4"), ("loc", "f8", (3,)), ("tic", "u8")], (10,))])
    array["vld"] = np.arange(12) % 3 != 0
    array["itr"]["itr"] = [-1, -1, 0, 1, 2, 3, 4, 5, 6, 7]
    array["itr"]["loc"] = np.arange(360).reshape(12, 10, 3)
    array["itr"]["tic"] = 2 ** 60 + np.arange(120, dtype=np.uint64).reshape(12, 10)
    return array


@pytest.mark.parametrize("selector,slot", [("first", 2), ("last", 9), (6, 8)])
@pytest.mark.parametrize("cold", [True, False])
def test_actual_iteration_projection_precedes_component_cap(selector, slot, cold, monkeypatch):
    array = nested()
    store = {}
    zarr2.open(store, mode="w").create_array("mfx", array, chunk=4)
    monkeypatch.setattr(zarr2.Array, "_read_all", lambda *_args: pytest.fail("Whole array read"))
    result = prepare_array(store, "mfx/itr/loc", cached=None if cold else array, cached_path="mfx",
                           rows=100, iteration=selector, plot=True)
    np.testing.assert_array_equal(result["data"], array["itr"]["loc"][array["vld"], slot])
    assert result["data"].shape == (8, 3)
    assert result["iteration_ids"] == list(range(8))
    assert result["shape"] == (12, 10, 3)
    assert "actual iteration" in result["note"]


def test_uint64_and_missing_ids_remain_exact_in_table():
    array = nested()
    array["itr"]["itr"][1, -1] = -1
    result = prepare_array(None, "mfx/itr/tic", cached=array, cached_path="mfx", iteration=7)
    assert result["data"].dtype == np.dtype("u8")
    assert np.ma.getmaskarray(result["data"])[0]
    assert result["data"][1] == array["itr"]["tic"][2, 9]
    assert int(result["data"][1]) > 2 ** 53


def test_variable_per_row_last_and_padding_raw_route():
    array = nested()
    array["itr"]["itr"][1, -1] = -1
    last = prepare_array(None, "mfx/itr/loc", cached=array, cached_path="mfx", iteration="last")["data"]
    np.testing.assert_array_equal(last[0], array["itr"]["loc"][1, 8])
    raw = prepare_array(None, "mfx/itr/loc", cached=array, cached_path="mfx", iteration="raw")["data"]
    np.testing.assert_array_equal(raw, array["itr"]["loc"])


def test_duplicate_ids_rejected_and_non_iteration_arrays_unchanged():
    array = nested()
    array["itr"]["itr"][1, -2] = 7
    with pytest.raises(ValueError, match="ambiguous"):
        prepare_array(None, "mfx/itr/loc", cached=array, cached_path="mfx", iteration=7)
    search = np.arange(60).reshape(20, 3)
    result = prepare_array(None, "grd/search_0", cached=search, cached_path="grd/search_0", iteration="last")
    np.testing.assert_array_equal(result["data"], search)


def test_flat_variable_iteration_groups_with_authoritative_valid_final_rows():
    array = np.zeros(7, dtype=[("itr", "i4"), ("tid", "i4"), ("vld", "?"), ("sta", "i4"), ("efo", "f8")])
    array["itr"] = [0, 1, 2, 0, 1, 0, 1]
    array["tid"] = [1, 1, 1, 2, 2, 3, 3]
    array["vld"] = True
    array["sta"] = [2, 2, 1, 2, 1, 4096, 4098]
    array["efo"] = [10, 20, 30, 40, 50, 60, 70]
    last = prepare_array(None, "mfx/efo", cached=array, cached_path="mfx", iteration="last")["data"]
    np.testing.assert_array_equal(last, [30, 50])
    first = prepare_array(None, "mfx/efo", cached=array, cached_path="mfx", iteration="first")["data"]
    np.testing.assert_array_equal(first, [10, 40])
    missing = prepare_array(None, "mfx/efo", cached=array, cached_path="mfx", iteration=2)["data"]
    assert missing[0] == 30 and np.ma.is_masked(missing[1])


@pytest.mark.parametrize("cold", [True, False])
@pytest.mark.parametrize("selector,valid_only", [("last", True), (7, True), ("first", False), ("raw", True)])
def test_record_fields_follow_validity_without_iteration_projection(cold, selector, valid_only):
    source = nested()
    array = np.zeros(len(source), dtype=source.dtype.descr + [("tim", "u8"), ("tid", "i4")])
    for name in source.dtype.names:
        array[name] = source[name]
    array["tim"] = 2 ** 60 + np.arange(len(array), dtype=np.uint64)
    array["tid"] = np.arange(len(array))
    store = {}
    zarr2.open(store, mode="w").create_array("mfx", array, chunk=4)
    for field in ("tim", "tid", "vld"):
        result = prepare_array(store, "mfx/" + field, cached=None if cold else array, cached_path="mfx",
                               iteration=selector, valid_only=valid_only)
        expected = array[field][array["vld"]] if valid_only and selector != "raw" else array[field]
        np.testing.assert_array_equal(result["data"], expected)
        assert result["data"].dtype == array[field].dtype
        assert not result["iteration_applied"]
        assert "iteration choice is not applicable" in result["note"]
