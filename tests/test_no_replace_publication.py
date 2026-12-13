"""Publication that never replaces a file, even one created at the last moment.

``file_transaction(overwrite=False)`` refuses destinations it finds, but another
program can create one after its last check. ``publish_new`` makes the check and
the move one file-system operation, so such a file is refused, not replaced.
"""

import errno
import os
import subprocess
import sys

import pytest

from minflux_viewer.core import file_transactions as ft

OTHER = b"another program's file"


def _other_program_creates(path):
    """Create *path* from a separate process, as a concurrent program would."""
    subprocess.run(
        [sys.executable, "-c",
         "import sys; open(sys.argv[1], 'xb').write(sys.argv[2].encode())",
         str(path), OTHER.decode()],
        check=True, timeout=60)


def _stage(folder, name="out.bin"):
    staging = folder / ".staging"
    staging.mkdir()
    stage = staging / name
    stage.write_bytes(b"prepared")
    return stage


@pytest.fixture(params=["native", "hard link", "reservation after EPERM",
                        "reservation after EIO"])
def strategy(request, monkeypatch):
    """Each way publish_new can publish: Windows renames without replacing,
    POSIX hard-links, and when ``link`` fails for any reason but an existing
    name (no hard links on this file system, or something else) the name is
    reserved with O_EXCL, which reports a real problem itself."""
    if request.param != "native":
        monkeypatch.setattr(ft, "_RENAME_REFUSES_EXISTING", False)
    if request.param.startswith("reservation"):
        code = errno.EPERM if request.param.endswith("EPERM") else errno.EIO

        def no_hard_links(*_args, **_kwargs):
            raise OSError(code, "link failed")
        monkeypatch.setattr(ft.os, "link", no_hard_links)
    return request.param


def test_publishes_when_the_name_is_free(tmp_path, strategy):
    stage = _stage(tmp_path)
    target = tmp_path / "out.bin"
    ft.publish_new(stage, target)
    assert target.read_bytes() == b"prepared"
    assert not stage.exists()


def test_refuses_an_existing_file_and_leaves_both_alone(tmp_path, strategy):
    stage = _stage(tmp_path)
    target = tmp_path / "out.bin"
    _other_program_creates(target)
    with pytest.raises(FileExistsError):
        ft.publish_new(stage, target)
    assert target.read_bytes() == OTHER
    assert stage.read_bytes() == b"prepared"


def _created_at_publication(monkeypatch, *names):
    """Let another program create these destinations after the transaction's
    last check, immediately before each is published."""
    real = ft.publish_new

    def late(stage, destination):
        if destination.name in names:
            _other_program_creates(destination)
        real(stage, destination)
    monkeypatch.setattr(ft, "publish_new", late)


def test_a_failed_replace_withdraws_the_reservation(tmp_path, monkeypatch):
    monkeypatch.setattr(ft, "_RENAME_REFUSES_EXISTING", False)

    def no_hard_links(*_args, **_kwargs):
        raise OSError(errno.EPERM, "hard links are not supported here")

    def replace_fails(*_args, **_kwargs):
        raise PermissionError("cannot replace")
    monkeypatch.setattr(ft.os, "link", no_hard_links)
    monkeypatch.setattr(ft.os, "replace", replace_fails)
    stage = _stage(tmp_path)
    target = tmp_path / "out.bin"
    with pytest.raises(PermissionError, match="cannot replace"):
        ft.publish_new(stage, target)
    assert not target.exists()                       # our empty reservation is gone
    assert stage.read_bytes() == b"prepared"


def test_a_stage_that_cannot_be_removed_does_not_unpublish(tmp_path, monkeypatch):
    """Once the hard link exists the file is published; failing to remove the
    stage must not report the publication as failed (the member would stay
    while the transaction rolled back the others)."""
    monkeypatch.setattr(ft, "_RENAME_REFUSES_EXISTING", False)
    real_unlink, refused = ft.os.unlink, []

    def busy_once(path, *args, **kwargs):
        if not refused and ".mfv-save-" in str(path):
            refused.append(path)
            raise OSError(errno.EBUSY, "stage busy")
        return real_unlink(path, *args, **kwargs)
    monkeypatch.setattr(ft.os, "unlink", busy_once)
    target = tmp_path / "out.bin"
    with ft.file_transaction([target], overwrite=False) as staged:
        staged[target].write_bytes(b"prepared")
    assert refused, "the stage removal was not exercised"
    assert target.read_bytes() == b"prepared"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out.bin"]     # clean-up retried


def _dangling_link(link, gone):
    """A link at *link* to the missing *gone*: a junction on Windows (no
    privilege needed), a symbolic link elsewhere."""
    gone.mkdir()
    try:
        if sys.platform == "win32":
            import _winapi
            _winapi.CreateJunction(str(gone), str(link))
        else:
            os.symlink(gone, link)
    except (ImportError, AttributeError, OSError) as exc:
        pytest.skip(f"cannot create a link here: {exc}")
    gone.rmdir()


def test_a_dangling_link_at_the_name_is_refused_not_followed(tmp_path):
    link, gone = tmp_path / "copy.msr", tmp_path / "elsewhere"
    _dangling_link(link, gone)
    try:
        with pytest.raises(FileExistsError):
            with ft.file_transaction([link], overwrite=False) as staged:
                staged[link].write_bytes(b"prepared")
        assert not gone.exists()                     # nothing written through the link
        assert os.path.lexists(link)
    finally:
        if sys.platform == "win32":
            os.rmdir(link)                           # removes the junction itself
        else:
            os.unlink(link)


def test_a_destination_created_after_the_last_check_is_not_replaced(
        tmp_path, monkeypatch, strategy):
    target = tmp_path / "out.bin"
    _created_at_publication(monkeypatch, "out.bin")
    with pytest.raises(FileExistsError):
        with ft.file_transaction([target], overwrite=False) as staged:
            staged[target].write_bytes(b"prepared")
    assert target.read_bytes() == OTHER
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out.bin"]     # no staging left


def test_members_already_published_are_withdrawn(tmp_path, monkeypatch, strategy):
    data, recipe = tmp_path / "data.npy", tmp_path / "data_viewer_metadata.json"
    _created_at_publication(monkeypatch, recipe.name)
    with pytest.raises(FileExistsError):
        with ft.file_transaction([data, recipe], overwrite=False) as staged:
            staged[data].write_bytes(b"data")
            staged[recipe].write_bytes(b"recipe")
    assert not data.exists()
    assert recipe.read_bytes() == OTHER
    assert sorted(p.name for p in tmp_path.iterdir()) == [recipe.name]


def test_overwrite_still_replaces(tmp_path):
    target = tmp_path / "out.bin"
    target.write_bytes(b"old")
    with ft.file_transaction([target]) as staged:
        staged[target].write_bytes(b"new")
    assert target.read_bytes() == b"new"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out.bin"]
