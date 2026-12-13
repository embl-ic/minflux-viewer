"""MSR is read-only even with old save preferences; Dataset Manager delegates."""

from types import SimpleNamespace

import pytest

pytest.importorskip("PyQt6")


from minflux_viewer.core.app_state import AppState
from minflux_viewer.ui.dialogs.save_dialog import _ALL_FORMATS, SaveProcessedDataDialog
from minflux_viewer.ui.tools.dataset_manager import DatasetManager


@pytest.fixture(scope="module")
def _app(qapp):
    yield qapp


@pytest.mark.parametrize("formats", [["mat", "msr"], ["msr"]])
def test_old_msr_preferences_cannot_offer_msr_in_save_dialog(_app, formats):
    assert "msr" not in _ALL_FORMATS
    prefs = {"data": {"export_formats": formats}, "file": {}}
    dlg = SaveProcessedDataDialog("ds1", prefs=prefs)
    assert dlg._format.findData("msr") == -1
    assert dlg._format.findData("mat") >= 0


def test_direct_msr_save_command_stops_before_selecting_data_or_path():
    from minflux_viewer.ui.controllers.save_export_controller import _save_as_format

    messages = []
    owner = SimpleNamespace(_state=SimpleNamespace(log=messages.append))
    _save_as_format(owner, "msr", "MSR")
    assert len(messages) == 1 and "MSR export is disabled" in messages[0]


def test_zarr_save_dialog_describes_self_contained_store(_app):
    prefs = {"data": {"export_formats": ["mat", "zarr"],
                      "export_content": ["raw", "snapshot"],
                      "export_include_recipe": False,
                      "export_include_derived": False}, "file": {}}
    dlg = SaveProcessedDataDialog("ds1", prefs=prefs)
    dlg._content_combo.setCurrentIndex(dlg._content_combo.findData("snapshot"))
    dlg._format.setCurrentIndex(dlg._format.findData("zarr"))

    opts = dlg.options()
    assert opts["fmt"] == "zarr" and opts["content"] == "raw"
    assert not dlg._content_combo.isEnabled()
    assert dlg._inc_recipe.isChecked() and not dlg._inc_recipe.isEnabled()
    assert dlg._inc_derived.isChecked() and not dlg._inc_derived.isEnabled()
    assert "inside the Zarr dataset" in dlg._inc_recipe.text()
    assert "inside the Zarr dataset" in dlg._inc_derived.text()
    assert "Self-contained MINFLUX Viewer Zarr v2" in dlg._format_note.text()
    assert not dlg._format_note.isHidden()
    dlg._format.setCurrentIndex(dlg._format.findData("mat"))
    assert dlg._format_note.isHidden()


def test_dataset_manager_save_as_delegates(_app):
    saved = []
    state = AppState()
    state.datasets.append(SimpleNamespace(
        file=SimpleNamespace(name="a.mat", datetime="", folder="/tmp"),
        prop=SimpleNamespace(num_dim=2, num_loc=10, num_traces=2, num_itr=1),
        metadata={}, name="a"))

    class _Owner:
        def save_dataset(self, ds):
            saved.append(ds)

        def dataset_view_status(self, i):
            return "None"

    dm = DatasetManager(state, _Owner())
    dm._save_dataset(0)
    assert len(saved) == 1 and saved[0] is state.datasets[0]
    dm._save_dataset(99)                               # out of range → no-op
    assert len(saved) == 1
