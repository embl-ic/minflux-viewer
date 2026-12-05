"""Readers that once chose their format by the file name alone.

A file opened by its content (``core.open_resolution``) arrives with a name
that does not say what it is, so the readers that dispatched on the suffix --
spreadsheet, ROI set, MBM bead table, sealed Zarr store -- now look at the
content when the suffix is not theirs, or when the content's signature
contradicts it (the router's own pre-flight rule). Tables in UTF-16 (Excel's
"Unicode Text") are read rather than failing with a decoding error.
"""

import zipfile

import numpy as np
import pytest

from minflux_viewer.core.open_resolution import Outcome, plan_open


def test_a_utf16_table_is_read(tmp_path):
    from minflux_viewer.core.spreadsheet_loader import read_table, read_table_preview

    path = tmp_path / "export.txt"
    path.write_text("x [nm]\ty [nm]\ttid\n10\t20\t0\n11\t21\t1\n", encoding="utf-16")
    for table in (read_table(path), read_table_preview(path)):
        assert table.headers == ["x [nm]", "y [nm]", "tid"]
        assert table.n_rows == 2


def test_a_canonical_utf16_csv_loads_directly(tmp_path):
    from minflux_viewer.core.loader_format_readers import load_csv

    path = tmp_path / "raw.csv"
    rows = ["itr,vld,tid,tim,loc_x,loc_y,loc_z"]
    rows += [f"0,1,{i},{i * 0.1},{i * 1e-8},{i * 2e-8},0" for i in range(6)]
    path.write_text("\n".join(rows) + "\n", encoding="utf-16")
    dataset = load_csv(path, apply_sidecar=False)
    assert dataset.prop.num_loc == 6


def test_a_delimited_table_without_its_extension_is_read(tmp_path):
    from minflux_viewer.core.spreadsheet_loader import read_table

    path = tmp_path / "locs"
    path.write_text("x [nm],y [nm]\n1,2\n3,4\n", encoding="utf-8")
    table = read_table(path)
    assert table.headers == ["x [nm]", "y [nm]"] and table.source_format == "csv"


def test_a_workbook_with_another_name_is_read(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    from minflux_viewer.core.spreadsheet_loader import read_table

    book = openpyxl.Workbook()
    book.active.append(["x", "y"])
    book.active.append([1.0, 2.0])
    path = tmp_path / "table.dat"
    book.save(path)
    table = read_table(path)
    assert table.headers == ["x", "y"] and table.source_format == "xlsx"


def test_a_roiset_zip_with_another_name_loads(qapp, tmp_path):
    roifile = pytest.importorskip("roifile")
    from minflux_viewer.core.roi import RoiStore

    rois = [roifile.ImagejRoi.frompoints(np.array([[1, 1], [9, 1], [9, 6]], dtype=float),
                                         name=f"roi{i}") for i in range(2)]
    path = tmp_path / "RoiSet.zip"
    roifile.roiwrite(str(path), rois)
    renamed = path.rename(tmp_path / "RoiSet.download")
    records = RoiStore().load(renamed)
    assert len(records) == 2


def test_an_mbm_table_with_another_name_is_recognised(tmp_path):
    from minflux_viewer.core.mbm_file import is_mbm_points_file, read_mbm_points

    table = np.zeros(4, dtype=[("gri", "i4"), ("xyz", "f8", 3), ("tim", "f8")])
    table["gri"] = [0, 0, 1, 1]
    path = tmp_path / "run_mbm.npy"
    np.save(path, table)
    renamed = path.rename(tmp_path / "run_mbm")
    assert is_mbm_points_file(renamed)
    assert read_mbm_points(renamed).size == 4


def test_a_sealed_store_with_another_name_opens(tmp_path):
    from minflux_viewer.core.loader import load_from_mfx_array
    from minflux_viewer.core.minflux_zarr import (
        load_minflux_zarr_project,
        pack_minflux_zarr,
        write_minflux_zarr,
    )

    dtype = np.dtype([("vld", np.bool_), ("tid", np.int64), ("tim", np.float64),
                      ("itr", np.int32), ("loc", np.float64, (3,))])
    raw = np.zeros(6, dtype=dtype)
    raw["vld"] = True
    raw["tid"] = np.arange(6)
    raw["loc"][:, 0] = np.linspace(0, 4e-7, 6)
    ds = load_from_mfx_array(raw, name="sealed", folder=str(tmp_path))
    package = pack_minflux_zarr(write_minflux_zarr(ds, tmp_path / "run.zarr"))
    renamed = package.rename(tmp_path / "run_backup.zip")
    project = load_minflux_zarr_project(renamed)
    assert project.datasets[0].prop.num_loc == ds.prop.num_loc


def test_a_workbook_named_csv_is_read_as_a_workbook(tmp_path):
    """The router opens it as a workbook; the reader must not parse it as CSV."""
    openpyxl = pytest.importorskip("openpyxl")
    from minflux_viewer.core.spreadsheet_loader import read_table

    book = openpyxl.Workbook()
    book.active.append(["x", "y"])
    book.active.append([1.0, 2.0])
    path = tmp_path / "workbook.csv"
    book.save(path)
    assert plan_open(path).outcome is Outcome.RESCUED
    table = read_table(path)
    assert table.headers == ["x", "y"] and table.source_format == "xlsx"


def test_a_roiset_zip_named_json_loads(qapp, tmp_path):
    roifile = pytest.importorskip("roifile")
    from minflux_viewer.core.roi import RoiStore

    roi = roifile.ImagejRoi.frompoints(np.array([[1, 1], [9, 1], [9, 6]], dtype=float))
    path = tmp_path / "rois.json"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("1.roi", roi.tobytes())
    assert plan_open(path).outcome is Outcome.RESCUED
    assert len(RoiStore().load(path)) == 1


def test_an_mbm_table_named_mat_is_read_as_numpy(tmp_path):
    """Both the router's predicate and the reader go by the content."""
    from minflux_viewer.core import formats
    from minflux_viewer.core.mbm_file import is_mbm_points_file, read_mbm_points

    table = np.zeros(4, dtype=[("gri", "i4"), ("xyz", "f8", 3), ("tim", "f8")])
    table["gri"] = [0, 0, 1, 1]
    path = tmp_path / "beads.mat"
    with path.open("wb") as handle:
        np.save(handle, table)
    decision = plan_open(path)
    assert decision.outcome is Outcome.RESCUED
    assert decision.spec.action is formats.OpenAction.MBM_INFO
    assert is_mbm_points_file(path)
    assert read_mbm_points(path).size == 4


def test_an_npz_with_an_extra_member_opens_by_its_extension(tmp_path):
    """An unclassified zip is uncertain, not a contradiction: NumPy reads it."""
    from minflux_viewer.core.dataset_io import load_dataset

    path = tmp_path / "extra.npz"
    np.savez(path, xnm=np.arange(4.0), ynm=np.arange(4.0))
    plain = plan_open(path).spec
    with zipfile.ZipFile(path, "a") as archive:
        archive.writestr("README.txt", "An optional description")
    decision = plan_open(path)
    assert decision.outcome is Outcome.OPEN and decision.spec is plain
    assert load_dataset(path).prop.num_loc == 4           # the script API too


def test_a_workbook_named_npz_still_contradicts_it(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    from minflux_viewer.core.dataset_io import load_dataset

    path = tmp_path / "table.npz"
    openpyxl.Workbook().save(path)
    assert plan_open(path).outcome is Outcome.RESCUED
    with pytest.raises(ValueError, match="Excel workbook"):
        load_dataset(path)


def _viewer_store(tmp_path, name):
    from minflux_viewer.core.loader import load_from_mfx_array
    from minflux_viewer.core.minflux_zarr import write_minflux_zarr

    raw = np.zeros(4, dtype=[("vld", "?"), ("tid", "i8"), ("itr", "i4"), ("loc", "f8", 3)])
    raw["vld"] = True
    raw["tid"] = np.arange(4)
    raw["loc"][:, 0] = np.arange(4) * 1e-8
    store = tmp_path / "store.zarr"
    write_minflux_zarr(load_from_mfx_array(raw, name="store", folder=str(tmp_path)), store)
    return store.rename(tmp_path / name)


def test_a_store_named_like_a_file_opens_as_a_store(tmp_path):
    decision = plan_open(_viewer_store(tmp_path, "store.json"))
    assert decision.outcome is Outcome.BY_CONTENT and decision.spec.key == "zarr"


def test_a_folder_named_like_a_file_is_an_ordinary_folder(tmp_path):
    """Left to the folder policy, never handed to the table reader."""
    folder = tmp_path / "data.csv"
    folder.mkdir()
    decision = plan_open(folder)
    assert decision.outcome is Outcome.UNSUPPORTED and decision.spec is None


def test_a_script_that_cannot_be_read_is_not_rescued_as_a_table(tmp_path):
    """Its first line has commas; that does not make a script a table."""
    from minflux_viewer.core import formats
    from minflux_viewer.core.open_resolution import rescue_after_failure

    path = tmp_path / "tool.py"
    path.write_bytes(b"# a, b, c -*- coding: no-such-codec -*-\nimport os, sys\n")
    spec = formats.resolve_open(path)
    assert spec.action is formats.OpenAction.SCRIPT_EDITOR
    assert rescue_after_failure(path, spec, error="unknown encoding") is None


_CANONICAL_ROWS = ["itr,vld,tid,tim,loc_x,loc_y,loc_z"] + [
    f"0,1,{i},{i * 0.1},{i * 1e-8},{i * 2e-8},0" for i in range(6)]


def _rescue(path, error):
    from minflux_viewer.core.open_resolution import rescue_after_failure

    first = plan_open(path)
    assert first.outcome is Outcome.OPEN        # text never overrides a name up front
    rescue = rescue_after_failure(path, first.spec, error=error)
    assert rescue is not None and rescue.outcome is Outcome.RESCUED
    return rescue


def test_a_csv_named_xlsx_is_read_as_text_once_rescued(tmp_path):
    """The workbook reader failed on it; the table reader then takes the
    content it was rescued as, not the name's reader a second time."""
    from minflux_viewer.core.spreadsheet_loader import read_table, read_table_preview

    path = tmp_path / "raw.xlsx"
    path.write_text("\n".join(_CANONICAL_ROWS) + "\n", encoding="utf-8")
    with pytest.raises(zipfile.BadZipFile):
        read_table(path)                         # by its name: the workbook reader
    rescue = _rescue(path, "File is not a zip file")
    assert rescue.content == "delimited"
    for table in (read_table(path, content=rescue.content),
                  read_table_preview(path, content=rescue.content)):
        assert table.headers[:2] == ["itr", "vld"] and table.n_rows == 6


def test_json_beads_named_mat_are_read_as_json_once_rescued(tmp_path):
    import json

    from minflux_viewer.core import formats
    from minflux_viewer.core.mbm_file import read_mbm_points

    path = tmp_path / "beads.mat"
    path.write_text(json.dumps([{"gri": i // 2, "xyz": [i * 1e-9, 0, 0], "tim": i * 0.1}
                                for i in range(4)]), encoding="utf-8")
    rescue = _rescue(path, "MAT load failed")
    assert rescue.spec.action is formats.OpenAction.MBM_INFO and rescue.content == "json"
    assert read_mbm_points(path, content=rescue.content).size == 4


def test_csv_beads_named_mat_are_rescued_as_beads_and_read_as_csv(tmp_path):
    """The bead-table predicate reads the content's extension during a rescue,
    so the table reaches the MBM window -- not the spreadsheet importer."""
    from minflux_viewer.core import formats
    from minflux_viewer.core.mbm_file import read_mbm_points

    path = tmp_path / "beads.mat"
    rows = ["gri\txyz_0\txyz_1\txyz_2\ttim"]
    rows += [f"{i // 2}\t{i * 1e-9}\t0\t0\t{i * 0.1}" for i in range(4)]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    rescue = _rescue(path, "MAT load failed")
    assert rescue.spec.action is formats.OpenAction.MBM_INFO and rescue.content == "delimited"
    points = read_mbm_points(path, content=rescue.content)
    assert points.size == 4 and np.allclose(points["tim"], [0, 0.1, 0.2, 0.3])


def test_a_json_roi_set_named_zip_loads_once_rescued(qapp, tmp_path):
    import json

    from minflux_viewer.core.roi import RoiStore

    path = tmp_path / "rois.zip"
    path.write_text(json.dumps({"rois": [{
        "id": "r1", "name": "box", "type": "rectangle",
        "geometry": {"x": 1.0, "y": 2.0, "w": 3.0, "h": 4.0}}]}), encoding="utf-8")
    rescue = _rescue(path, "File is not a zip file")
    assert rescue.content == "json"
    assert len(RoiStore().load(path, content=rescue.content)) == 1


def test_a_filter_bound_that_is_not_a_number_is_named_when_read(tmp_path):
    """Found when the preset is read -- not part-way through adding its rows."""
    import json

    from minflux_viewer.core.filter_io import load_filter_json

    path = tmp_path / "bad-bound.json"
    path.write_text(json.dumps([{"apply": True, "attribute": "xnm", "min": "oops", "max": 10},
                                {"attribute": "ynm", "min": "5", "max": None}]),
                    encoding="utf-8")
    with pytest.raises(ValueError) as caught:
        load_filter_json(path)
    message = str(caught.value)
    assert "row 1: min must be a number, not 'oops'" in message
    assert "row 2: max must be a number, not None" in message
    assert "row 2: min" not in message            # a numeric string was always read


def test_the_script_api_refuses_a_mislabelled_file_and_says_what_it_is(tmp_path):
    """A script names the file it means: no silent switch of reader."""
    import io

    from minflux_viewer.core.dataset_io import load_dataset

    buf = io.BytesIO()
    np.save(buf, np.zeros(5))
    path = tmp_path / "locs.json"
    path.write_bytes(buf.getvalue())
    with pytest.raises(ValueError, match=r"named \.json but its content is a NumPy array"):
        load_dataset(path)
