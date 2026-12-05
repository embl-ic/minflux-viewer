"""The folder template: one declared policy per place that accepts a folder.

User decision 2026-12-03: opening every file and sub-folder of a folder is
neither safe nor useful, so each case declares its depth, the files it takes,
the sub-folders that are items, and always skips system files and links.
"""

import os

import pytest

from minflux_viewer.core.folder_policy import (
    FOLDER_CASES,
    MAIN_WINDOW_FOLDER,
    MSR_READER_BATCH,
    FolderPolicy,
    is_system_entry,
    scan_folder,
)


@pytest.fixture
def folder(tmp_path):
    root = tmp_path / "acquisition"
    root.mkdir()
    for name in ("b.npy", "A.npy", "image.png", "notes.docx", "._b.npy", ".DS_Store",
                 "Thumbs.db", "~$book.xlsx"):
        (root / name).write_bytes(b"")
    (root / "run.zarr").mkdir()
    (root / "nested").mkdir()
    (root / "nested" / "deep.npy").write_bytes(b"")
    return root


@pytest.mark.parametrize("name", ["._run.npy", ".DS_Store", "__MACOSX", "Thumbs.db",
                                  "desktop.ini", "~$table.xlsx", ".hidden"])
def test_system_entries_are_recognised(name):
    assert is_system_entry(name)


@pytest.mark.parametrize("name", ["run.npy", "a.b.json", "Desktop", "x_._y.mat"])
def test_ordinary_names_are_not_system_entries(name):
    assert not is_system_entry(name)


def test_main_window_takes_direct_children_and_zarr_stores(folder):
    scan = scan_folder(folder, MAIN_WINDOW_FOLDER)
    assert [p.name for p in scan.files] == ["A.npy", "b.npy", "image.png"]
    assert [p.name for p in scan.item_dirs] == ["run.zarr"]
    assert [p.name for p in scan.items] == ["A.npy", "b.npy", "image.png", "run.zarr"]
    reasons = {path.name: reason for path, reason in scan.skipped}
    for name in ("._b.npy", ".DS_Store", "Thumbs.db", "~$book.xlsx"):
        assert reasons[name] == "system or hidden entries"
    assert reasons["nested"] == "sub-folders (not searched)"
    assert reasons["notes.docx"] == "files of other types (not considered)"
    assert "deep.npy" not in {p.name for p in scan.files}


def test_a_store_not_named_zarr_is_an_item_by_its_content(folder):
    import json

    from minflux_viewer.core.minflux_zarr import FORMAT_ATTR, FORMAT_ID

    store = folder / "renamed"
    store.mkdir()
    (store / ".zgroup").write_text("{}", encoding="utf-8")
    (store / ".zattrs").write_text(json.dumps({FORMAT_ATTR: FORMAT_ID}), encoding="utf-8")
    scan = scan_folder(folder, MAIN_WINDOW_FOLDER)
    assert "renamed" in {p.name for p in scan.item_dirs}


def test_every_level_only_by_an_explicit_choice(tmp_path):
    (tmp_path / "a" / "b").mkdir(parents=True)
    (tmp_path / "top.msr").write_bytes(b"")
    (tmp_path / "a" / "mid.MSR").write_bytes(b"")
    (tmp_path / "a" / "b" / "low.obf").write_bytes(b"")
    (tmp_path / "a" / "._mid.msr").write_bytes(b"")
    assert [p.name for p in scan_folder(tmp_path, MSR_READER_BATCH).files] == ["top.msr"]
    every = scan_folder(tmp_path, MSR_READER_BATCH, depth=None).files
    assert sorted(p.name for p in every) == ["low.obf", "mid.MSR", "top.msr"]


def test_links_are_not_followed(tmp_path):
    target = tmp_path / "elsewhere"
    target.mkdir()
    (target / "x.msr").write_bytes(b"")
    root = tmp_path / "root"
    root.mkdir()
    try:
        os.symlink(target, root / "link", target_is_directory=True)
    except (OSError, NotImplementedError):
        # Windows without the symlink privilege: a junction is the link a
        # user there actually meets, and needs no privilege.
        try:
            import _winapi

            _winapi.CreateJunction(str(target), str(root / "link"))
        except (ImportError, AttributeError, OSError):
            pytest.skip("neither a symbolic link nor a junction can be made here")
    scan = scan_folder(root, MSR_READER_BATCH, depth=None)
    assert scan.files == []
    assert [(p.name, reason) for p, reason in scan.skipped] == [("link", "links (not followed)")]


def test_a_scan_stops_at_its_entry_limit(tmp_path):
    for index in range(5):
        (tmp_path / f"{index}.npy").write_bytes(b"")
    policy = FolderPolicy(name="tiny", purpose="open-data", depth=1,
                          extensions=frozenset({".npy"}), max_entries=3)
    scan = scan_folder(tmp_path, policy)
    assert scan.truncated and len(scan.files) == 3


def test_depth_zero_means_the_folder_is_the_item(tmp_path):
    policy = FolderPolicy(name="store", purpose="open-data", depth=0)
    scan = scan_folder(tmp_path, policy)
    assert scan.item_dirs == [tmp_path] and scan.files == []


def test_skipped_entries_are_summarised_per_reason(folder):
    lines = scan_folder(folder, MAIN_WINDOW_FOLDER).skipped_summary()
    assert any(line.startswith("4 system or hidden entries:") for line in lines)


def test_every_case_is_declared_once_with_a_purpose_and_an_owner():
    purposes = {"open-data", "batch-convert", "discover-code", "location", "output"}
    names = [case.name for case in FOLDER_CASES]
    assert len(names) == len(set(names))
    for case in FOLDER_CASES:
        assert case.purpose in purposes, case.name
        assert case.owner, case.name
        # Every level is only ever an explicit per-run choice (or a store's
        # own inventory), never what a drop does by default.
        if case.purpose == "open-data":
            assert case.depth in (0, 1), case.name
        assert case.skip_system and not case.follow_links, case.name
    assert MAIN_WINDOW_FOLDER.confirm_above == 20
