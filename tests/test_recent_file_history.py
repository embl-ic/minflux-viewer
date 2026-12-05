"""History updates compare spellings without contacting old files or shares."""

import os
from pathlib import Path

import pytest

from minflux_viewer.core.app_state import MAX_RECENT_REMEMBERED, AppState


def test_recording_recent_file_does_not_probe_any_stored_path(tmp_path, monkeypatch):
    state = AppState()
    state.save_prefs = lambda: None
    target = tmp_path / "new.py"
    target.write_text("pass", encoding="utf-8")
    old = [str(tmp_path / "offline" / f"{i}.py") for i in range(1000)]
    state.prefs["file"]["recent_files"] = old + [str(target.parent / "." / target.name)]
    probes = []

    def is_file(path):
        probes.append(path)
        assert path == target, "Only the newly added file may be probed"
        return True

    def no_resolve(*args, **kwargs):
        pytest.fail("History recording must not resolve filesystem paths")

    monkeypatch.setattr(Path, "resolve", no_resolve)
    monkeypatch.setattr(Path, "is_file", is_file)
    state.record_recent_file(str(target))
    assert probes == [target]
    assert state.prefs["file"]["recent_files"] == [str(target), *old][:MAX_RECENT_REMEMBERED]
    assert state.prefs["file"]["default_folder"] == str(target.parent)


@pytest.mark.skipif(os.name != "nt", reason="Windows mapped-drive spelling")
def test_mapped_drive_spelling_and_case_insensitive_dedup_are_preserved(monkeypatch):
    state = AppState()
    state.save_prefs = lambda: None
    state.prefs["file"]["recent_files"] = [r"i:\Data\old.py", r"I:\Data\TOOL.py"]
    monkeypatch.setattr(Path, "is_file", lambda path: True)
    monkeypatch.setattr(Path, "resolve", lambda *a, **k: pytest.fail("Resolved a mapped drive"))
    state.record_recent_file(r"I:\Data\tool.py")
    assert state.prefs["file"]["recent_files"] == [r"I:\Data\tool.py", r"i:\Data\old.py"]
    assert state.prefs["file"]["default_folder"] == r"I:\Data"
