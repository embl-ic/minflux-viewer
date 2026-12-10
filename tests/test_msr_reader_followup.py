"""Source navigation and export/QC tools keep their separate Reader roles."""
import copy
from pathlib import Path

import numpy as np
import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QDialog, QHeaderView, QInputDialog

from tests import test_msr_workspace as fixtures

acquisition_file = fixtures.acquisition_file
workspace = fixtures.workspace


@pytest.mark.parametrize("operation", ["preview", "open"])
def test_export_contents_buttons_work_after_preview_or_open(workspace, qtbot, monkeypatch, operation):
    dialog, _state = workspace
    buttons = [button for button in dialog.findChildren(fixtures.QPushButton)
               if button.parentWidget() is dialog.tasks.widget(1) and
               button.text() in {"Datasets / fields / images…", "Datasets / Fields included…", "Apply choices to export scope…"}]
    assert len(buttons) == 2 and all(button.isEnabled() for button in buttons)
    if operation == "preview":
        dialog._start_inspection_task(lambda report: 42, lambda value: None, "QC")
        qtbot.waitUntil(lambda: dialog._preview_task is None, timeout=10000)
    else:
        dialog._on_open_in_viewer()
        qtbot.waitUntil(lambda: dialog._viewer_open_task is None, timeout=10000)
    dialog.tasks.setCurrentIndex(1)
    assert all(button.isEnabled() for button in buttons)
    opened = []
    monkeypatch.setattr(dialog._export_fields_dialog, "exec", lambda: opened.append(dialog.export_tree.topLevelItemCount()) or QDialog.DialogCode.Rejected)
    buttons[0].click()
    assert opened and opened[0] > 0
    monkeypatch.setattr(fixtures.QMessageBox, "question", lambda *_a, **_kw: fixtures.QMessageBox.StandardButton.Apply)
    buttons[1].click()
    assert "Export choices applied" in dialog._status.text()


def test_preview_preserves_explicitly_disabled_controls(workspace, qtbot):
    dialog, _state = workspace
    disabled = next(button for button in dialog.findChildren(fixtures.QPushButton)
                    if button.parentWidget() is dialog.tasks.widget(1) and button.text().startswith("Apply choices"))
    disabled.setEnabled(False)
    dialog._start_inspection_task(lambda report: 42, lambda value: None, "QC")
    qtbot.waitUntil(lambda: dialog._preview_task is None, timeout=10000)
    assert not disabled.isEnabled()


def test_full_source_names_are_accessible_by_horizontal_scrolling(workspace, qtbot):
    dialog, _state = workspace
    item = next(iter(dialog._sources.values()))
    full_name = "long_filename_" * 20 + ".msr"
    item.setText(0, full_name)
    dialog.show()
    dialog._source_split.setSizes([200, 900])
    qtbot.waitUntil(lambda: dialog.sources_tree.horizontalScrollBar().maximum() > 0)
    assert item.text(0) == full_name
    assert dialog.sources_tree.textElideMode() == Qt.TextElideMode.ElideNone
    dialog.sources_tree.horizontalScrollBar().setValue(dialog.sources_tree.horizontalScrollBar().maximum())
    assert dialog.sources_tree.horizontalScrollBar().value() > 0
    assert dialog.tree.textElideMode() == Qt.TextElideMode.ElideLeft


def test_source_menu_reveals_clicked_file_and_opens_folder_itself(workspace, monkeypatch, tmp_path):
    from minflux_viewer.plugins.msr_reader import workspace as module
    from minflux_viewer.ui.common import file_manager
    dialog, _state = workspace
    files, folders = [], []
    monkeypatch.setattr(file_manager, "reveal_in_file_manager", files.append)
    monkeypatch.setattr(module.QDesktopServices, "openUrl", lambda url: folders.append(url.toLocalFile()) or True)
    file_item = next(iter(dialog._sources.values()))
    dialog._open_source_location(file_item)
    assert str(files[0]) == dialog._current_path
    from PyQt6.QtWidgets import QTreeWidgetItem
    folder_item = QTreeWidgetItem(["folder"])
    folder_item.setData(0, module.ROLE, {"folder": str(tmp_path)})
    dialog._open_source_location(folder_item)
    assert [Path(path) for path in folders] == [tmp_path]


@pytest.mark.parametrize("accepted", [True, False])
def test_export_contents_secondary_dialog_applies_or_restores_choices(workspace, monkeypatch, accepted):
    dialog, state = workspace
    saved = copy.deepcopy((dialog.field_selection, dialog.image_field_selection, dialog.sequence_selection))
    def choose():
        dialog.export_tree.topLevelItem(0).setCheckState(0, Qt.CheckState.Unchecked)
        return QDialog.DialogCode.Accepted if accepted else QDialog.DialogCode.Rejected
    monkeypatch.setattr(dialog._export_fields_dialog, "exec", choose)
    dialog._edit_export_contents()
    assert not state.datasets
    if accepted:
        assert not next(iter(dialog.field_selection.values()))["checked"]
    else:
        assert (dialog.field_selection, dialog.image_field_selection, dialog.sequence_selection) == saved
    assert dialog._export_fields_dialog.isAncestorOf(dialog.export_tree)


def test_long_names_do_not_change_minimum_width_and_columns_resize(workspace, qtbot):
    dialog, _state = workspace
    dialog.show()
    qtbot.wait(10)
    before = dialog.minimumSizeHint().width()
    dialog.viewing.setText("Viewing: " + "very_long_directory_and_file_" * 50 + ".msr")
    dialog.tree.topLevelItem(0).setText(0, "long_filename_" * 100 + ".msr")
    qtbot.wait(10)
    assert dialog.minimumSizeHint().width() <= before + 1
    header = dialog.tree.header()
    assert all(header.sectionResizeMode(i) == QHeaderView.ResizeMode.Interactive for i in range(4))
    header.resizeSection(0, 225)
    assert header.sectionSize(0) == 225
    assert dialog.tree.textElideMode() == Qt.TextElideMode.ElideLeft


def test_file_level_mbm_chooser_skips_runs_without_points(workspace, monkeypatch):
    dialog, _state = workspace
    entry = dialog.parsed["datasets"][0]
    empty = {**entry, "obf_stack_index": 99, "display_name": "empty", "_mbm": None}
    dialog.parsed["datasets"] = [empty, entry]
    dialog.tree.setCurrentItem(dialog.tree.topLevelItem(0))
    monkeypatch.setattr(QInputDialog, "getItem", lambda *_a: pytest.fail("Only one dataset has MBM"))
    _key, selected = dialog._context_entry(component="_mbm")
    assert selected is entry


def test_recorded_roi_and_beads_share_acquisition_frame_after_viewer_alignment(qtbot):
    from PyQt6.QtWidgets import QWidget

    from minflux_viewer.core.dataset import AttributeComponent, build_localization_dataset
    from minflux_viewer.ui.tools.mbm_info_window import open_mbm_info
    ds = build_localization_dataset(name="example", x_nm=np.array([100., 200.]), y_nm=np.array([300., 400.]),
                                    z_nm=np.array([10., 20.]), source_version="simulation")
    points = np.array([(1, [1e-6, 2e-6, 0.], 0.), (1, [1.01e-6, 2e-6, 0.], 1.)],
                      dtype=[("gri", "u4"), ("xyz", "f8", (3,)), ("tim", "f8")])
    ds.mbm = AttributeComponent({"points": points})
    ds.metadata.update(msr_dataset_did="own", native_zarr_root_attrs={"rois": [
        {"linked_dta": "own", "corners": [[0., 0.], [1e-6, 1e-6]]},
        {"linked_dta": "other", "corners": [[1., 1.], [2., 2.]]}]})
    matrix = np.eye(4)
    matrix[:3, 3] = 100000
    ds.state["render_transform_2d"] = {"matrix_4x4": matrix.tolist()}
    owner = QWidget()
    qtbot.addWidget(owner)
    info, error = open_mbm_info(owner, ds)
    qtbot.addWidget(info)
    assert error is None
    assert len(info._region.acquisition_rois) == 1
    roi = next(item for item in info._region.plot.listDataItems() if item.name() == "acquisition ROI 1")
    np.testing.assert_array_equal(roi.getData()[0], [0., 1., 1., 0., 0.])
    np.testing.assert_allclose(info._region.data_bounds_nm[0], [100., 300., 10.])
    np.testing.assert_allclose(info._beads[0]["pos_nm"], [1005., 2000., 0.])
    info.close()


def test_mapping_button_is_preview_only_and_delivered_after_task_cleanup(workspace, qtbot, monkeypatch):
    from minflux_viewer.plugins.msr_reader import mapping_preview
    dialog, state = workspace
    calls = []
    monkeypatch.setattr(mapping_preview, "start_mapping_preview", lambda *args: calls.append(args))
    next(b for b in dialog.findChildren(fixtures.QPushButton) if b.text() == "Preview confocal mapping…").click()
    assert calls and not state.datasets
    delivered = []
    dialog._start_inspection_task(lambda report: 42, lambda value: delivered.append((value, dialog._preview_task)), "QC")
    qtbot.waitUntil(lambda: bool(delivered), timeout=10000)
    assert delivered == [(42, None)]


def test_mapping_sampler_caps_rows_before_converting_coordinates():
    from minflux_viewer.plugins.msr_reader.mapping_preview import _sample_positions
    source = np.zeros(150000, dtype=[("itr", [("loc", "f8", (3,))], (11,))])
    source["itr"]["loc"][:, -1] = [1., 2., 3.]
    sampled = _sample_positions(source)
    assert len(sampled) <= 20000
    np.testing.assert_array_equal(sampled[0], [1., 2., 3.])


def test_mapping_qc_samples_valid_finite_rows_across_chunks():
    from minflux_viewer.plugins.msr_reader.mapping_preview import _sample_positions
    source = np.zeros(210000, dtype=[("loc", "f8", (3,)), ("vld", "?")])
    source["loc"][:] = np.nan
    source["loc"][-30:] = [1., 2., 3.]
    source["vld"][-20:] = True
    sampled = _sample_positions(source)
    assert sampled.shape == (20, 3)
    np.testing.assert_array_equal(sampled, np.tile([1., 2., 3.], (20, 1)))


def test_mapping_preview_reads_and_samples_on_workers_without_opening(workspace, qtbot, monkeypatch):
    import threading

    from PyQt6.QtWidgets import QVBoxLayout

    from minflux_viewer.core.confocal_mapping import ConfocalCandidate, ConfocalMappingTransform
    from minflux_viewer.plugins.msr_reader import mapping_preview
    from minflux_viewer.ui.analysis.confocal_mapping_dialog import (
        ConfocalMappingChoice,
        ConfocalMappingOptions,
    )

    dialog, state = workspace
    entry = dialog.parsed["datasets"][0]
    entry["_mfx"]["loc"][:] = [1.5e-6, 1.5e-6, 0.]
    candidate = ConfocalCandidate(1, "channel", (4, 4), "YX", "float64", 0., 0., 1e-6, 1e-6,
                                 None, None, ((0., 4e-6), (0., 4e-6)), ())
    options = ConfocalMappingOptions((ConfocalMappingChoice(candidate, "signal"),), "2D", "bilinear", "manual")
    monkeypatch.setattr(mapping_preview, "detect_confocal_candidates", lambda *_a, **_kw: [candidate])
    monkeypatch.setattr(mapping_preview, "discover_confocal_candidates", lambda *_a, **_kw: [candidate])
    class Choice(mapping_preview.ConfocalMappingOptionsDialog):
        def exec(self):
            return QDialog.DialogCode.Accepted
        def options(self):
            return options
    class Overlay(QDialog):
        def __init__(self, *_a, **_kw):
            super().__init__(dialog)
            QVBoxLayout(self)
            self.transform = ConfocalMappingTransform()
        def exec(self):
            return QDialog.DialogCode.Accepted
    monkeypatch.setattr(mapping_preview, "ConfocalMappingOptionsDialog", Choice)
    monkeypatch.setattr(mapping_preview, "ConfocalManualAlignmentDialog", Overlay)
    workers = []
    def load(*_a):
        workers.append(threading.get_ident())
        return np.full((4, 4), 7.)
    monkeypatch.setattr(mapping_preview, "load_confocal_candidate_array", load)
    original = mapping_preview.sample_confocal_signal
    def sample(*args, **kwargs):
        workers.append(threading.get_ident())
        return original(*args, **kwargs)
    monkeypatch.setattr(mapping_preview, "sample_confocal_signal", sample)
    plots = []
    monkeypatch.setattr(dialog, "_plot_data", lambda *args: plots.append(args))
    saved = copy.deepcopy(dialog.field_selection)
    dialog._map_confocal_preview()
    qtbot.waitUntil(lambda: bool(plots), timeout=10000)
    assert dialog._preview_task is None and not state.datasets
    assert dialog.field_selection == saved
    assert len(workers) == 2 and all(t != threading.get_ident() for t in workers)
    np.testing.assert_array_equal(plots[0][0], np.full(80, 7.))


def test_retired_inspection_drops_an_already_queued_result(workspace, qtbot, monkeypatch):
    import threading

    from minflux_viewer.ui.common import background_tasks

    dialog, _state = workspace
    dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
    tasks, delivered = [], []
    class Pool:
        def start(self, task):
            tasks.append(task)
    monkeypatch.setattr(background_tasks, "shared_thread_pool", lambda *_a: Pool())
    dialog._start_inspection_task(lambda report: 42, delivered.append, "QC")
    worker = threading.Thread(target=tasks[0].run)
    worker.start()
    worker.join(5)
    assert not worker.is_alive()
    dialog.close()
    qtbot.wait(30)
    assert delivered == []
