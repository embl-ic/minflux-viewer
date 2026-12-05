"""Opening a named file: its extension first, its content second.

``core.open_resolution`` (user decision 2026-12-03): a known extension is
trusted; a binary signature that contradicts it skips the doomed attempt
(pre-flight); a failed open is checked once and reopened as what the content
is, never chained; an unknown or missing extension goes straight to content.
"""

import io
import json
import logging
import zipfile

import numpy as np
import pytest

from minflux_viewer.core import formats
from minflux_viewer.core.open_resolution import (
    LOGGER_NAME,
    Outcome,
    plan_open,
    rescue_after_failure,
)


def _npy_bytes(array=None) -> bytes:
    buf = io.BytesIO()
    np.save(buf, np.zeros(5) if array is None else array)
    return buf.getvalue()


# --------------------------------------------------------------------------- #
# Rule 1: a known extension is trusted
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name,content,key", [
    ("a.npy", _npy_bytes(), "npy"),
    ("a.mat", b"MATLAB 5.0 MAT-file" + b"\x00" * 120, "mat"),
    ("a.msr", b"OMAS_BF\n\xff\xff" + b"\x00" * 64, "msr"),
    ("a.obf", b"OMAS_BF\n\xff\xff" + b"\x00" * 64, "msr"),
    ("a.csv", b"x [nm],y [nm]\n1,2\n", "csv"),
    ("a.tif", b"II*\x00" + b"\x00" * 64, "tiff"),
    ("a.tif", b"II+\x00\x08\x00\x00\x00" + b"\x00" * 64, "tiff"),   # BigTIFF
    ("a.png", b"\x89PNG\r\n\x1a\n" + b"\x00" * 64, "raster_image"),
    ("a.ims", b"\x89HDF\r\n\x1a\n" + b"\x00" * 64, "hdf5_image"),
    ("a.pdf", b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n" + b"\x00" * 64, "vector_image"),
    ("a.svg", b'<?xml version="1.0"?>\n<svg width="10,5" height="4"></svg>', "vector_image"),
    ("a.svgz", b"\x1f\x8b\x08\x00" + b"\x00" * 64, "vector_image"),
])
def test_a_known_extension_opens_as_itself(tmp_path, name, content, key):
    path = tmp_path / name
    path.write_bytes(content)
    decision = plan_open(path)
    assert decision.outcome is Outcome.OPEN
    assert decision.spec.key == key
    assert not decision.content_based


def test_a_missing_file_still_goes_to_its_loader(tmp_path):
    """The loader reports a missing file properly; refusing here would hide it."""
    decision = plan_open(tmp_path / "absent.mat")
    assert decision.outcome is Outcome.OPEN and decision.spec.key == "mat"


def test_text_structure_never_overrides_an_extension(tmp_path):
    """A .csv holding JSON text is still opened as a table: text is advisory."""
    path = tmp_path / "odd.csv"
    path.write_text('[{"x": 1}]', encoding="utf-8")
    decision = plan_open(path)
    assert decision.outcome is Outcome.OPEN and decision.spec.key == "csv"


# --------------------------------------------------------------------------- #
# Rule 2: a contradicting signature skips the doomed attempt
# --------------------------------------------------------------------------- #
def test_a_numpy_array_named_json_opens_as_numpy(tmp_path):
    """The motivating case -- and without the pre-flight a large one first
    raised the "very large JSON, open anyway?" prompt, then failed."""
    path = tmp_path / "data.json"
    path.write_bytes(_npy_bytes())
    decision = plan_open(path)
    assert decision.outcome is Outcome.RESCUED
    assert decision.spec.key == "npy"
    assert decision.claimed.key == "json" and decision.content == "npy"
    assert "NumPy" in decision.reason and ".json" in decision.reason


def test_an_obf_file_named_npy_goes_to_the_msr_reader(tmp_path):
    path = tmp_path / "acq.npy"
    path.write_bytes(b"OMAS_BF\n\xff\xff" + b"\x00" * 64)
    decision = plan_open(path)
    assert decision.outcome is Outcome.RESCUED
    assert decision.spec.action is formats.OpenAction.MSR_READER


def test_a_macos_companion_is_named_and_not_opened(tmp_path):
    """``._run.npy`` is what macOS leaves on exFAT/SMB drives: not data."""
    path = tmp_path / "._run.npy"
    path.write_bytes(b"\x00\x05\x16\x07\x00\x02\x00\x00Mac OS X        " + b"\x00" * 40)
    decision = plan_open(path)
    assert decision.outcome is Outcome.NOT_SUPPORTED and decision.spec is None
    assert "macOS" in decision.reason


def test_a_mislabelled_workbook_goes_to_the_spreadsheet_route(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    book = openpyxl.Workbook()
    book.active.append(["x", "y"])
    path = tmp_path / "table.npz"
    book.save(path)
    decision = plan_open(path)
    assert decision.outcome is Outcome.RESCUED
    assert decision.spec.action is formats.OpenAction.SPREADSHEET_DIALOG


# --------------------------------------------------------------------------- #
# Rule 4: no usable extension
# --------------------------------------------------------------------------- #
def test_no_extension_uses_the_content(tmp_path):
    path = tmp_path / "noext_data"
    path.write_bytes(_npy_bytes())
    decision = plan_open(path)
    assert decision.outcome is Outcome.BY_CONTENT and decision.spec.key == "npy"
    assert "no extension" in decision.reason


def test_an_unknown_extension_holding_an_obf_file_opens_in_the_reader(tmp_path):
    path = tmp_path / "acquisition.bin"
    path.write_bytes(b"OMAS_BF\n\xff\xff" + b"\x00" * 64)
    decision = plan_open(path)
    assert decision.outcome is Outcome.BY_CONTENT
    assert decision.spec.key == "msr"
    assert "extension .bin is not a known format" in decision.reason


def test_json_without_its_extension_goes_through_the_json_rules(tmp_path):
    """Content-based routing reuses the registry predicates: a filter preset
    named .txt still reaches the Filter dialog, not the data loader."""
    path = tmp_path / "preset.dat"
    path.write_text(json.dumps([{"apply": True, "attribute": "efo",
                                 "value_as": "per loc", "min": 1, "max": 10}]),
                    encoding="utf-8")
    decision = plan_open(path)
    assert decision.outcome is Outcome.BY_CONTENT
    assert decision.spec.key == "filter_preset"


@pytest.mark.parametrize("name,content", [
    ("figure", b"%PDF-1.4\n" + b"\x00" * 64),
    ("figure.out", b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0,0,10,10"/>'),
])
def test_a_drawing_without_its_extension_opens_as_a_drawing(tmp_path, name, content):
    """The SVG's first line has commas: it must not be taken for a table."""
    path = tmp_path / name
    path.write_bytes(content)
    decision = plan_open(path)
    assert decision.outcome is Outcome.BY_CONTENT
    assert decision.spec.key == "vector_image"


def test_unidentifiable_is_unsupported(tmp_path):
    path = tmp_path / "x.bin"
    path.write_bytes(bytes(range(256)) * 4)          # binary, no signature
    decision = plan_open(path)
    assert decision.outcome is Outcome.UNSUPPORTED and decision.spec is None


# --------------------------------------------------------------------------- #
# Rule 3: a failed open is checked once
# --------------------------------------------------------------------------- #
def test_a_failed_open_of_another_kind_is_rescued_once(tmp_path):
    """A .json that fails as JSON but is a delimited table opens as one."""
    path = tmp_path / "locs.json"
    path.write_text("x,y,tid\n1,2,3\n", encoding="utf-8")
    decision = plan_open(path)
    assert decision.outcome is Outcome.OPEN and decision.spec.key == "json"
    rescue = rescue_after_failure(path, decision.spec, error="Expecting value")
    assert rescue is not None and rescue.outcome is Outcome.RESCUED
    assert rescue.spec.action is formats.OpenAction.SPREADSHEET_DIALOG
    assert rescue.rescue_of == "json" and rescue.content_based


def test_a_failure_of_the_same_kind_keeps_its_own_error(tmp_path):
    """A corrupt .npy is reported as a corrupt .npy, not as something else."""
    path = tmp_path / "broken.npy"
    path.write_bytes(_npy_bytes()[:20])
    spec = plan_open(path).spec
    assert rescue_after_failure(path, spec) is None


def test_a_failure_with_unknown_content_keeps_its_own_error(tmp_path):
    path = tmp_path / "broken.msr"
    path.write_bytes(bytes(range(256)) * 4)
    assert rescue_after_failure(path, plan_open(path).spec) is None


def test_a_sealed_zarr_store_named_zip_is_recognised(tmp_path):
    path = tmp_path / "store.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(".zgroup", '{"zarr_format": 2}')
        archive.writestr(".zattrs", "{}")
    decision = plan_open(path)
    assert decision.outcome is Outcome.RESCUED and decision.spec.key == "zarr_zip"


def test_a_zarr_directory_resolves_to_zarr(tmp_path):
    store = tmp_path / "canonical.zarr"
    store.mkdir()
    decision = plan_open(store)
    assert decision.spec.key == "zarr" and decision.outcome is Outcome.OPEN


def test_an_application_store_not_named_zarr_opens_as_one(tmp_path):
    from minflux_viewer.core.minflux_zarr import FORMAT_ATTR, FORMAT_ID

    store = tmp_path / "renamed_store"
    store.mkdir()
    (store / ".zgroup").write_text('{"zarr_format": 2}', encoding="utf-8")
    (store / ".zattrs").write_text(json.dumps({FORMAT_ATTR: FORMAT_ID}), encoding="utf-8")
    decision = plan_open(store)
    assert decision.outcome is Outcome.BY_CONTENT and decision.spec.key == "zarr"


def test_an_ordinary_folder_is_left_to_the_folder_policy(tmp_path):
    decision = plan_open(tmp_path)
    assert decision.spec is None and decision.outcome is Outcome.UNSUPPORTED


def test_a_zarr_v3_store_is_named_not_opened(tmp_path):
    store = tmp_path / "image.ome.zarr"
    store.mkdir()
    (store / "zarr.json").write_text("{}", encoding="utf-8")
    decision = plan_open(store)
    assert decision.outcome is Outcome.NOT_SUPPORTED and "napari" in decision.reason


# --------------------------------------------------------------------------- #
# Point 4: every decision is recorded for the Console
# --------------------------------------------------------------------------- #
def test_every_decision_is_written_to_the_file_open_logger(tmp_path, caplog):
    path = tmp_path / "data.json"
    path.write_bytes(_npy_bytes())
    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        plan_open(path)
    lines = [record.getMessage() for record in caplog.records if record.name == LOGGER_NAME]
    assert any("RESCUED" in line and "data.json" in line for line in lines)
