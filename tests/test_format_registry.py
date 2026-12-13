"""The single registry of formats this application reads and writes.

Its whole purpose is that the format tables scattered across the writers, the
save dialog, Preferences, the MSR reader and the drag-and-drop router stop
disagreeing. So the tests pin it against each of those tables: if one drifts,
this fails rather than a user discovering it.
"""

import inspect
import json

import pytest

from minflux_viewer.core import formats as F
from minflux_viewer.core.formats import OpenAction, resolve_open


# --------------------------------------------------------------------------- #
# Agreement with the tables it replaces
# --------------------------------------------------------------------------- #
def test_matches_the_writer_table():
    from minflux_viewer.core.save import _RAW_ONLY_FORMATS, DATA_FORMATS

    assert {spec.key for spec in F.save_formats()} == set(DATA_FORMATS)
    assert F.raw_only_formats() == _RAW_ONLY_FORMATS


def test_matches_the_fresh_install_preference():
    from minflux_viewer.core.app_state import DEFAULT_PREFS

    assert set(F.default_save_formats()) == set(DEFAULT_PREFS["data"]["export_formats"])


def test_matches_the_router_tables():
    from minflux_viewer.ui.main_window import _SUPPORTED_EXTS, MainWindow

    assert set(F.supported_extensions()) == set(_SUPPORTED_EXTS)
    # A Dataset-Manager row accepts two different verbs: the apply-to-this-
    # dataset kinds, and every openable data format (which the row cannot
    # receive, so it is opened as a new dataset instead of being refused).
    assert set(MainWindow.DROP_ON_DATASET_EXTS) == (
        set(F.drop_on_dataset_extensions()) | set(F.supported_extensions()))
    assert set(F.drop_on_dataset_extensions()) <= set(MainWindow.DROP_ON_DATASET_EXTS)


def test_router_folder_and_script_tables_match_the_registry():
    from minflux_viewer.ui.controllers.window_support import _FOLDER_SCAN_EXTS, _SCRIPT_EXTS

    assert _FOLDER_SCAN_EXTS == F.folder_scan_extensions()
    assert _SCRIPT_EXTS == F.action_extensions(OpenAction.SCRIPT_EDITOR) == (".py",)


def test_a_script_opens_when_named_but_a_folder_drop_skips_it():
    """A folder drop means "open the data in it"; scripts and images beside it
    stay shut (an image folder would otherwise open one window per file)."""
    assert ".py" in F.supported_extensions()
    assert ".py" not in F.folder_scan_extensions()
    images = {ext for spec in F.FORMATS if spec.action is OpenAction.IMAGE_VIEWER
              for ext in spec.extensions}
    assert {".tif", ".png", ".jpg", ".ims", ".h5"} <= images
    assert set(F.folder_scan_extensions()) == (
        set(F.supported_extensions()) - {".py"} - images)


def test_obf_is_read_like_msr():
    assert F.resolve_open("acq.obf").key == "msr"
    assert F.extension_for("msr") == ".msr"


def test_an_extension_override_resolves_as_if_named_so(tmp_path):
    """What content-based opening uses: a JSON kind keeps the .json rules."""
    path = _write(tmp_path / "rois.txt", {"version": 1, "rois": []})
    assert resolve_open(path).key == "spreadsheet"
    assert resolve_open(path, extension=".json").action is OpenAction.ROI_MANAGER


def test_action_extensions_are_only_the_unshared_ones():
    """A shared extension is decided by content, so it never belongs to one action."""
    assert set(F.action_extensions(OpenAction.ROI_MANAGER)) == set(F.roi_extensions())
    assert ".json" not in F.action_extensions(OpenAction.FILTER_DIALOG)


def test_msr_is_read_only_to_preserve_original_acquisitions():
    msr = next(spec for spec in F.FORMATS if spec.key == "msr")
    assert msr.readable and not msr.writable and not msr.offered
    assert msr.writer is None
    assert "msr" not in {spec.key for spec in F.save_formats()}
    assert "msr" not in F.default_save_formats()
    with pytest.raises(ValueError, match="no registered backend writer"):
        F.writer_for("msr")


def test_npz_reads_but_no_longer_writes():
    npz = next(spec for spec in F.FORMATS if spec.key == "npz")
    assert npz.readable and not npz.writable
    assert ".npz" in F.supported_extensions()


# --------------------------------------------------------------------------- #
# Routing: opening a file is not always "load a dataset"
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name,action", [
    ("acq.msr", OpenAction.MSR_READER),
    ("acq.obf", OpenAction.MSR_READER),
    ("data.mat", OpenAction.DATASET),
    ("data.npy", OpenAction.DATASET),
    ("store.zarr", OpenAction.DATASET),
    ("old.npz", OpenAction.DATASET),
    ("image.tif", OpenAction.IMAGE_VIEWER),
    ("image.png", OpenAction.IMAGE_VIEWER),
    ("photo.JPG", OpenAction.IMAGE_VIEWER),
    ("volume.ims", OpenAction.IMAGE_VIEWER),
    ("array.h5", OpenAction.IMAGE_VIEWER),
    ("table.csv", OpenAction.SPREADSHEET_DIALOG),
    ("book.xlsx", OpenAction.SPREADSHEET_DIALOG),
    ("set.roi", OpenAction.ROI_MANAGER),
    ("set.zip", OpenAction.ROI_MANAGER),
    ("analysis.py", OpenAction.SCRIPT_EDITOR),
])
def test_extension_routes_to_its_action(tmp_path, name, action):
    path = tmp_path / name
    path.write_bytes(b"")
    spec = resolve_open(path)
    assert spec is not None and spec.action is action


def test_unsupported_extension_resolves_to_nothing(tmp_path):
    path = tmp_path / "notes.docx"
    path.write_bytes(b"")
    assert resolve_open(path) is None


# --------------------------------------------------------------------------- #
# The .json fork -- the reason content detection exists
# --------------------------------------------------------------------------- #
def _write(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_roi_json_goes_to_the_roi_manager(tmp_path):
    path = _write(tmp_path / "rois.json", {"version": 1, "rois": []})
    assert resolve_open(path).action is OpenAction.ROI_MANAGER


def test_filter_json_goes_to_the_filter_dialog(tmp_path):
    path = _write(tmp_path / "preset.json", [
        {"apply": True, "attribute": "efo", "value_as": "per loc",
         "min": 1.0, "max": 10.0},
    ])
    assert resolve_open(path).action is OpenAction.FILTER_DIALOG


def test_metadata_sidecar_is_a_recipe_not_data(tmp_path):
    from minflux_viewer.core.save import METADATA_JSON_MARKER

    path = _write(tmp_path / "x_viewer_metadata.json",
                  {METADATA_JSON_MARKER: 1, "content": "raw"})
    assert resolve_open(path).action is OpenAction.METADATA_RECIPE


def test_plain_localization_json_is_still_data(tmp_path):
    """Data is the fallback: it is the only .json with no positive marker.

    The old router tried to load data *first* and looked for a filter preset
    only if that raised, so a malformed data file was indistinguishable from a
    filter file. Detection is now explicit and ordered.
    """
    path = _write(tmp_path / "locs.json", [
        {"vld": True, "tid": 1, "itr": 3, "loc": [1e-9, 2e-9, 0.0], "efo": 10.0},
    ])
    spec = resolve_open(path)
    assert spec is not None and spec.action is OpenAction.DATASET
    assert spec.key == "json"


def test_json_detection_order_is_the_strongest_claim_first():
    """Self-identifying first, shape guesses next, plain data last.

    ⚠ The metadata sidecar is the only ``.json`` kind that names itself, with a
    dedicated top-level marker. The other two are guesses about shape — and a
    sidecar legitimately *contains* both a ``"rois"`` list and filter specs, so
    on shape alone it looks like either of them. Probing the ROI test first made
    every sidecar route to the ROI Manager.
    """
    order = {spec.key: spec.detect_order
             for spec in F.FORMATS if ".json" in spec.extensions}
    assert order["metadata_sidecar"] < order["roi_set"] < order["filter_preset"]
    assert order["json"] == max(order.values()), "plain data must be probed last"


def test_a_metadata_sidecar_is_not_mistaken_for_the_roi_set_it_contains(tmp_path):
    """The reported bug: saving in any format then re-opening the sidecar."""
    import json

    from minflux_viewer.core.roi import is_roi_json_file

    sidecar = tmp_path / "run_viewer_metadata.json"
    sidecar.write_text(json.dumps({
        "minflux_viewer_metadata": 1,
        "content": "raw",
        "name": "run.msr | channel",
        "filters": [{"attribute": "efo", "lo": 1.0, "hi": 2.0}],
        # A sidecar carries the dataset's whole ROI set — the shape a ROI-set
        # file has, which is why the shape test alone is not enough.
        "rois": [{"id": "a", "name": "rectangle-1", "type": "rectangle",
                  "geometry": {"bounds": [0, 0, 1, 1]}, "dataset_id": "d0"}],
    }), encoding="utf-8")

    assert is_roi_json_file(sidecar) is False
    spec = resolve_open(sidecar)
    assert spec.key == "metadata_sidecar"
    assert spec.action is F.OpenAction.METADATA_RECIPE


def test_a_real_roi_set_still_routes_to_the_manager(tmp_path):
    import json

    from minflux_viewer.core.roi import is_roi_json_file

    roi_set = tmp_path / "regions.json"
    roi_set.write_text(json.dumps({"version": 1, "rois": [
        {"id": "a", "name": "rectangle-1", "type": "rectangle",
         "geometry": {"bounds": [0, 0, 1, 1]}}]}), encoding="utf-8")
    assert is_roi_json_file(roi_set) is True
    assert resolve_open(roi_set).action is F.OpenAction.ROI_MANAGER


def test_an_unreadable_json_falls_through_rather_than_aborting(tmp_path):
    """A predicate that raises means "not this kind", not "stop routing"."""
    path = tmp_path / "broken.json"
    path.write_text("{ this is not json", encoding="utf-8")
    spec = resolve_open(path)
    assert spec is not None and spec.key == "json"


# --------------------------------------------------------------------------- #
# Compound extensions -- several unrelated formats share the zip container
# --------------------------------------------------------------------------- #
def test_sealed_zarr_package_is_not_mistaken_for_a_roiset(tmp_path):
    """``.zarr.zip`` must beat ``.zip``.

    ``Path.suffix`` is ``.zip``, so a sealed store resolved to the RoiSet format
    and a dropped package went to the ROI Manager.
    """
    package = tmp_path / "acquisition.zarr.zip"
    package.write_bytes(b"")
    spec = resolve_open(package)
    assert spec is not None
    assert spec.key == "zarr_zip"
    assert spec.action is OpenAction.DATASET

    roiset = tmp_path / "rois.zip"
    roiset.write_bytes(b"")
    assert resolve_open(roiset).action is OpenAction.ROI_MANAGER


def test_sealed_package_keeps_its_writer_but_has_left_the_save_ui():
    """It saves the same content as the directory store, in one file.

    Its menu entry was withdrawn (2026-09-08) -- one Zarr form is enough in the
    menus, and the directory store is the one that can take a processing-only
    update -- but the writer, the reader and every caller are kept, which is the
    distinction ``offered`` exists to express: ``writable`` says a writer exists,
    ``offered`` says the UI lists it.
    """
    spec = next(s for s in F.FORMATS if s.key == "zarr_zip")
    assert spec.readable and spec.writable and spec.default_offered
    assert not spec.offered
    assert "zarr_zip" in {s.key for s in F.save_formats()}
    assert "zarr_zip" not in {s.key for s in F.offered_save_formats()}
    assert "zarr_zip" not in F.default_save_formats()
    # Raw-canonical plus separate processing state, never a baked snapshot.
    assert spec.raw_only and "zarr_zip" in F.raw_only_formats()


def test_offered_order_is_the_save_menu_order():
    """Declaration order IS menu order, so the Save As menu, the Save/Export
    dropdown and the Preferences checkboxes cannot list formats differently."""
    assert [s.key for s in F.offered_save_formats()] == [
        "zarr", "npy", "mat", "json", "csv"]


def test_only_the_directory_store_takes_a_processing_only_update():
    """A zip appends rather than replaces a member, so it is always rewritten.

    This is the one behavioural difference between the two Zarr formats, and it
    is why both exist.
    """
    from minflux_viewer.ui.controllers.save_export_controller import _save_as_format

    source = inspect.getsource(_save_as_format)
    assert 'self._zarr_overwrite_mode(path) if fmt == "zarr" else "replace"' in source


@pytest.mark.parametrize("stem,expected", [
    ("run", "run.zarr.zip"),
    ("run.zarr", "run.zarr.zip"),
    ("run.zarr.zip", "run.zarr.zip"),
])
def test_compound_extension_is_applied_without_doubling(stem, expected):
    """``with_suffix`` replaces only the last suffix.

    It turns ``run.zarr`` into ``run.zarr.zip`` correctly but also turns an
    already correct ``run.zarr.zip`` into ``run.zarr.zarr.zip``.
    """
    assert F.normalize_path("zarr_zip", stem).name == expected
    assert F.normalize_path("zarr", "run.zarr.zip").name == "run.zarr"


def test_compound_extension_outranks_the_container_magic_number(tmp_path):
    """xlsx, a RoiSet and a sealed store are all zips.

    The zip signature only says "this is a zip", and must not override an
    explicit ``.zarr.zip``. Sniffing once reported "extension '.zarr.zip' but
    the content is xlsx" and routed a sealed store into the spreadsheet
    column-mapping dialog. The member names now tell the zips apart, and a
    sealed store's are those of a Zarr root.
    """
    import zipfile

    from minflux_viewer.core.open_resolution import Outcome, plan_open

    package = tmp_path / "sealed.zarr.zip"
    with zipfile.ZipFile(package, "w") as archive:
        archive.writestr(".zgroup", '{"zarr_format": 2}')

    decision = plan_open(package)
    assert decision.spec.key == "zarr_zip"
    assert decision.outcome is Outcome.OPEN, decision.reason


def test_a_real_xlsx_is_still_a_spreadsheet(tmp_path):
    """The compound rule must not swallow ordinary single-suffix files."""
    from minflux_viewer.core.open_resolution import plan_open

    book = tmp_path / "table.xlsx"
    book.write_bytes(b"")
    assert plan_open(book).spec.key == "spreadsheet"


# --------------------------------------------------------------------------- #
# The GUI route: what a dropped file actually does
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def _app(qapp):
    return qapp


def _minflux_raw(n_loc=8, n_itr=2):
    import numpy as np

    dtype = np.dtype([
        ("vld", np.bool_), ("tid", np.int64), ("tim", np.float64),
        ("itr", np.int32), ("efo", np.float32),
        ("dcr", np.float32, (2,)), ("loc", np.float64, (3,)),
    ])
    raw = np.zeros(n_loc * n_itr, dtype=dtype)
    raw["vld"] = True
    raw["tid"] = np.repeat(np.arange(n_loc), n_itr)
    raw["tim"] = np.repeat(np.linspace(0.0, 3.0, n_loc), n_itr)
    raw["itr"] = np.tile(np.arange(n_itr), n_loc)
    raw["efo"] = np.arange(n_loc * n_itr, dtype=np.float32) + 5.0
    raw["loc"][:, 0] = np.repeat(np.linspace(0, 4e-7, n_loc), n_itr)
    raw["loc"][:, 1] = np.repeat(np.linspace(0, 3e-7, n_loc), n_itr)
    return raw


def test_dropping_a_sealed_package_opens_it_as_a_dataset(_app, tmp_path):
    """The whole point of the sealed package: drop it and it opens.

    It resolved to the RoiSet format before (``Path.suffix`` is ``.zip``), so a
    dropped package opened the ROI Manager and no dataset appeared.
    """
    from minflux_viewer.core.app_state import AppState
    from minflux_viewer.core.loader import load_from_mfx_array
    from minflux_viewer.core.minflux_zarr import (
        pack_minflux_zarr,
        write_minflux_zarr,
    )
    from minflux_viewer.ui.main_window import MainWindow

    ds = load_from_mfx_array(_minflux_raw(), name="sealed", folder=str(tmp_path))
    ds.state["filter_specs"] = [{"attribute": "efo", "mode": "per loc",
                                 "itr": "last", "lo": 1.0, "hi": 500.0,
                                 "lo_inc": True, "hi_inc": True}]
    package = pack_minflux_zarr(write_minflux_zarr(ds, tmp_path / "run.zarr"))

    window = MainWindow(AppState())
    try:
        before = len(window._state.datasets)
        window._route_file(str(package))
        # Opening a store runs on a worker thread now.
        import time

        from PyQt6.QtWidgets import QApplication

        deadline = time.time() + 60.0
        while time.time() < deadline and getattr(window, "_zarr_io_tasks", []):
            QApplication.instance().processEvents()
            time.sleep(0.02)
        QApplication.instance().processEvents()
        assert len(window._state.datasets) == before + 1, (
            "a sealed .zarr.zip must open as a dataset, not go to the ROI Manager")
        opened = window._state.datasets[-1]
        assert opened.prop.num_loc == ds.prop.num_loc
        assert opened.state["filter_specs"] == ds.state["filter_specs"]
    finally:
        window.close()


def test_an_undecided_json_is_classified_off_the_ui_thread_then_opened(_app, tmp_path,
                                                                     monkeypatch):
    """A ``.json`` the fast path cannot decide is neither guessed to be data nor
    decoded on the UI thread: a background task classifies it, then it opens."""
    from types import SimpleNamespace

    from minflux_viewer.ui.controllers import file_open_controller as foc

    path = tmp_path / "padded.json"
    path.write_text(" " * 70_000 + json.dumps([{"apply": True, "attribute": "efo",
                                                "value_as": "per loc", "min": 1, "max": 10}]),
                    encoding="utf-8")
    started, opened = [], []
    owner = SimpleNamespace(
        _status_label=SimpleNamespace(setText=lambda text: None),
        _state=SimpleNamespace(log=lambda *args: None),
        _begin_file_io=started.append, _is_shutting_down=False,
        _on_file_load_failed=lambda *args: opened.append(("failed", args)))
    monkeypatch.setattr(foc, "_dispatch_open",
                        lambda _owner, p, spec: opened.append((p, spec.key)))
    foc._route_file(owner, str(path))
    assert len(started) == 1 and opened == []        # nothing opened, nothing guessed
    started[0].run()                                 # the worker, run in-thread here
    assert opened == [(str(path), "filter_preset")]


def test_a_folder_drop_keeps_its_policy_for_an_undecided_json(_app, tmp_path, monkeypatch):
    """A sequence the fast path cannot decide must not open from a folder drop
    once the background classification finds it is one (user decision D4)."""
    from types import SimpleNamespace

    from minflux_viewer.ui.controllers import file_open_controller as foc

    folder = tmp_path / "run"
    folder.mkdir()
    sequence = folder / "seq.json"
    sequence.write_text(" " * 70_000 + json.dumps(
        {"id": "Imaging_2D", "Itr": [{"Mode": {"id": "mflx", "pattern": "hexagon"}}]}),
        encoding="utf-8")
    started, routed, opened, logged = [], [], [], []
    owner = SimpleNamespace(
        _status_label=SimpleNamespace(setText=lambda text: None),
        _state=SimpleNamespace(log=lambda text, *args: logged.append(text)),
        _begin_file_io=started.append, _is_shutting_down=False,
        route_paths=routed.append,
        _on_file_load_failed=lambda *args: opened.append(("failed", args)))
    monkeypatch.setattr(foc, "_dispatch_open",
                        lambda _owner, p, spec: opened.append((p, spec.key)))
    foc._route_path(owner, str(folder))
    assert routed == [] and len(started) == 1
    started[0].run()
    assert opened == []
    assert any("not opened (not data): seq.json" in text for text in logged)


def test_saving_a_sealed_package_matches_the_directory_store(tmp_path):
    """Both Zarr forms carry identical content; only the container differs."""
    import numpy as np

    from minflux_viewer.core.loader import load_from_mfx_array
    from minflux_viewer.core.minflux_zarr import load_minflux_zarr_project
    from minflux_viewer.core.save import save_processed

    ds = load_from_mfx_array(_minflux_raw(), name="both", folder=str(tmp_path))
    ds.state["filter_specs"] = [{"attribute": "efo", "mode": "per loc",
                                 "itr": "last", "lo": 1.0, "hi": 500.0,
                                 "lo_inc": True, "hi_inc": True}]

    written = {}
    for fmt, stem in (("zarr", "as_dir"), ("zarr_zip", "as_file")):
        paths = save_processed(
            ds, data_path=tmp_path / stem, fmt=fmt, content="raw",
            include={"attrs": True, "derived": False, "recipe": True},
        )
        # Both are self-contained: the processing lives inside, so neither
        # writes the sidecar the other formats rely on.
        assert not any(p.name.endswith("_viewer_metadata.json") for p in paths)
        written[fmt] = paths[0]

    assert written["zarr"].is_dir()
    assert written["zarr_zip"].is_file()
    assert written["zarr_zip"].name == "as_file.zarr.zip"

    directory = load_minflux_zarr_project(written["zarr"]).datasets[0]
    sealed = load_minflux_zarr_project(written["zarr_zip"]).datasets[0]
    for key in directory.components.mfx_raw.keys():
        np.testing.assert_array_equal(
            np.asarray(directory.components.mfx_raw.get(key)),
            np.asarray(sealed.components.mfx_raw.get(key)),
        )
    assert sealed.state["filter_specs"] == ds.state["filter_specs"]


def test_a_sealed_package_refuses_a_baked_snapshot(tmp_path):
    """Raw-canonical plus separate state, like the directory store."""
    from minflux_viewer.core.loader import load_from_mfx_array
    from minflux_viewer.core.save import save_processed

    ds = load_from_mfx_array(_minflux_raw(), name="snap", folder=str(tmp_path))
    with pytest.raises(ValueError, match=r"\.zarr\.zip stores canonical raw"):
        save_processed(ds, data_path=tmp_path / "s", fmt="zarr_zip",
                       content="snapshot", include={"recipe": True})


@pytest.mark.parametrize("closed_meanwhile", [False, True], ids=["row kept", "row closed"])
def test_an_undecided_json_dropped_on_a_row_is_applied_to_that_row(
        _app, tmp_path, closed_meanwhile):
    """The background classification carries the row's dataset by key: a
    padded filter preset dropped on dataset B lands on B, not on the active A
    -- and on nothing if B was closed meanwhile (final review, finding 3)."""
    from types import SimpleNamespace

    from minflux_viewer.core.dataset_key import DatasetKey
    from minflux_viewer.ui.controllers import file_open_controller as foc

    path = tmp_path / "padded.json"
    path.write_text(" " * 70_000 + json.dumps([{"apply": True, "attribute": "efo",
                                                "value_as": "per loc", "min": 1, "max": 10}]),
                    encoding="utf-8")
    keys = [DatasetKey(1), DatasetKey(2)]
    started, applied, logged = [], [], []
    state = SimpleNamespace(
        datasets=[SimpleNamespace(name="A"), SimpleNamespace(name="B")], active_idx=0,
        log=lambda text, *args, **kwargs: logged.append(text),
        key_at=lambda idx: keys[idx],
        index_of=lambda key: keys.index(key) if key in keys else None)
    owner = SimpleNamespace(
        _state=state, _status_label=SimpleNamespace(setText=lambda text: None),
        _begin_file_io=started.append, _is_shutting_down=False,
        _drop_filter_file=lambda idx, p: applied.append(idx),
        _drop_roi_file=lambda idx, p: applied.append(("roi", idx)),
        _drop_metadata_sidecar=lambda idx, p: applied.append(("sidecar", idx)),
        _on_file_load_failed=lambda *args: applied.append(("failed", args)))
    assert foc.drop_file_on_dataset(owner, 1, str(path)) is True
    assert len(started) == 1 and applied == []
    if closed_meanwhile:
        keys.remove(DatasetKey(2))
    started[0].run()
    if closed_meanwhile:
        assert applied == [] and any("since been closed" in text for text in logged)
    else:
        assert applied == [1]                     # B, while A stayed active
