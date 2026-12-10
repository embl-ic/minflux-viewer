"""Reload and View image series report failures instead of losing views or mislabelling them.

- Reload exists to re-read a source that changed on disk. When the active
  source was moved or deleted, it must refuse with a message and keep the
  parsed views, rather than discarding them and then raising from the
  button's slot (fatal in the application, which installs no excepthook).
- View image series distinguishes "this file has no image series" from
  "its image series could not be read". A read failure is an error, not
  missing information.
"""
from __future__ import annotations

import copy
from pathlib import Path

import pytest
from PyQt6.QtWidgets import QApplication, QMessageBox, QPushButton

from minflux_viewer.msr.msr_parser import parse_general
from tests import test_msr_root_selection as root_fixtures
from tests import test_msr_workspace as fixtures

acquisition_file = fixtures.acquisition_file
workspace = fixtures.workspace
two_sources = root_fixtures.two_sources


def test_reload_of_a_moved_source_keeps_its_views_and_reports(workspace, qtbot, monkeypatch):
    dialog, _state = workspace
    errors = []
    monkeypatch.setattr(QMessageBox, "warning", lambda _parent, _title, message: errors.append(message))
    source = Path(dialog._current_path)
    roots = dialog.tree.topLevelItemCount()
    assert roots >= 1
    source.rename(source.with_name("moved-away.msr"))
    button = next(b for b in dialog.findChildren(QPushButton) if b.text() == "Reload active parsed file…")
    with qtbot.capture_exceptions() as raised:
        button.click()
    assert dialog.tree.topLevelItemCount() == roots, "the views were discarded before the source was checked"
    assert not raised, [str(exc) for _type, exc, _tb in raised]
    assert dialog._current_path == str(source)
    assert dialog.sources_tree.isEnabled()
    assert len(errors) == 1
    assert "retained" in errors[0]


def test_an_unreadable_image_series_is_an_error_not_missing_info(workspace, monkeypatch):
    dialog, state = workspace
    notes, warnings, beeps = [], [], []
    monkeypatch.setattr(state, "log", lambda message, level="INFO", **_kw: notes.append((message, level)))
    monkeypatch.setattr(QMessageBox, "warning", lambda _parent, _title, message: warnings.append(message))
    monkeypatch.setattr(QApplication, "beep", lambda: beeps.append(True))
    monkeypatch.setattr(dialog, "_gather_image_series_for_dialog",
                        lambda **_kwargs: [{"raw_index": 3, "name": "confocal"}])

    def unreadable(*_args, **_kwargs):
        raise OSError("cannot decode stack 3")

    monkeypatch.setattr("minflux_viewer.core.obf_image_source.ObfImageSource", unreadable)
    dialog._view_images()
    assert len(warnings) == len(beeps) == 1
    assert warnings[0].startswith("[ERROR] View image series...:"), warnings[0]
    assert "cannot decode stack 3" in warnings[0]
    assert any(level == "ERROR" for _message, level in notes)


@pytest.mark.parametrize("failure", ["worker", "start", "changed", "deleted"])
def test_failed_reload_retains_cached_views_and_choices(workspace, monkeypatch, tmp_path, failure):
    dialog, _state = workspace
    path = dialog._current_path
    parsed = dialog.parsed
    roots = [dialog.tree.topLevelItem(i) for i in range(dialog.tree.topLevelItemCount())]
    dialog.field_selection = {"remember": {"checked": False}}
    choices = copy.deepcopy(dialog.field_selection)
    errors = []
    monkeypatch.setattr(QMessageBox, "warning", lambda _parent, _title, message: errors.append(message))

    def start(*_args):
        if failure == "start":
            raise OSError("cannot start read")
        dialog._worker = object()

    monkeypatch.setattr(dialog, "_start_parse_worker", start)
    dialog._reload()
    if failure == "worker":
        dialog._on_parse_failed("invalid MSR header")
    elif failure in {"changed", "deleted"}:
        result = parse_general(path, str(tmp_path), log=lambda _line: None)
        if failure == "changed":
            with Path(path).open("ab") as stream:
                stream.write(b"changed")
        else:
            Path(path).unlink()
        dialog._on_parse_done(result)
    assert dialog.parsed is parsed
    assert dialog._parsed_sources[path] is parsed
    assert dialog.field_selection == choices
    assert [dialog.tree.topLevelItem(i) for i in range(dialog.tree.topLevelItemCount())] == roots
    assert len(errors) == 1 and "retained" in errors[0]
    assert dialog._worker is None and dialog._reload_path is None
    assert dialog.sources_tree.isEnabled() and dialog.tree.isEnabled() and dialog.tasks.isEnabled()


def test_successful_reload_replaces_cached_view_only_after_parse(workspace, monkeypatch, tmp_path):
    dialog, _state = workspace
    old = dialog.parsed
    path = dialog._current_path
    dialog.field_selection = {"remember": {"checked": False}}
    monkeypatch.setattr(dialog, "_start_parse_worker", lambda *_args: None)
    dialog._reload()
    assert dialog.parsed is old and dialog.tree.topLevelItemCount() == 1
    fresh = parse_general(path, str(tmp_path), log=lambda _line: None)
    dialog._on_parse_done(fresh)
    assert dialog.parsed is fresh and dialog._parsed_sources[path] is fresh
    assert dialog.tree.topLevelItemCount() == 1
    assert "remember" not in dialog.field_selection
    assert dialog._reload_path is None and dialog.tree.isEnabled()


def test_image_header_read_failure_reports_error(workspace, monkeypatch):
    dialog, _state = workspace
    dialog.parsed.pop("image_series", None)
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda _parent, _title, message: warnings.append(message))
    monkeypatch.setattr(QApplication, "beep", lambda: None)

    def failed_scan(*_args):
        raise OSError("cannot read OBF headers")

    monkeypatch.setattr("minflux_viewer.core.obf_image_source.list_obf_image_series", failed_scan)
    dialog._view_images()
    assert len(warnings) == 1
    assert warnings[0].startswith("[ERROR] View image series...:")
    assert "cannot read OBF headers" in warnings[0]


def test_reload_replaces_all_aliases_but_retains_other_sources(two_sources, monkeypatch, tmp_path):
    dialog, _state, first, _entry, second, _other_entry = two_sources
    other_path = dialog._root_path(second)
    other_parsed = dialog._parsed_sources[other_path]
    dialog.tree.setCurrentItem(first)
    path = dialog._current_path
    dialog.tree.clearSelection()
    first.setSelected(True)
    dialog._duplicate_parsed_roots()
    assert dialog.tree.topLevelItemCount() == 3
    monkeypatch.setattr(dialog, "_start_parse_worker", lambda *_args: None)
    dialog._reload()
    assert dialog.tree.topLevelItemCount() == 3
    dialog._on_parse_done(parse_general(path, str(tmp_path), log=lambda _line: None))
    assert dialog.tree.topLevelItemCount() == 2
    assert sum(dialog._root_path(dialog.tree.topLevelItem(i)) == path for i in range(2)) == 1
    assert dialog._parsed_sources[other_path] is other_parsed
    assert dialog.tree.indexOfTopLevelItem(second) >= 0


def test_image_read_failure_does_not_prevent_other_selected_files(two_sources, monkeypatch):
    dialog, _state, first, _entry, second, _other_entry = two_sources
    dialog.tree.clearSelection()
    first.setSelected(True)
    second.setSelected(True)
    current = dialog._current_path
    other = dialog._root_path(first)
    assert other != current
    dialog._parsed_sources[other].pop("image_series", None)
    scanned, notices = [], []

    def scan(path):
        scanned.append(path)
        return [{"raw_index": 3, "name": "confocal"}]

    def open_series(_indices, *, parsed, **_kwargs):
        assert parsed is dialog._parsed_sources[other]
        return True

    def failed_current():
        raise OSError("cannot decode active image")

    monkeypatch.setattr("minflux_viewer.core.obf_image_source.list_obf_image_series", scan)
    monkeypatch.setattr(dialog, "_view_current_images", failed_current)
    monkeypatch.setattr(dialog, "_open_obf_series_group", open_series)
    monkeypatch.setattr(dialog, "_view_notice", lambda kind, names, **kwargs: notices.append((names, kwargs)))
    dialog._view_images()
    assert scanned == [other]
    assert len(notices) == 2
    assert any(kwargs.get("available") for _names, kwargs in notices)
    assert any("cannot decode active image" in str(kwargs.get("error")) for _names, kwargs in notices)
