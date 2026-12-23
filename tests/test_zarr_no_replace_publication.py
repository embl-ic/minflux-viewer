"""Zarr saves refuse late destinations without losing another writer's data."""

import errno
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from minflux_viewer.core import file_transactions as ft
from minflux_viewer.core import minflux_zarr as mz
from minflux_viewer.core.dataset_io import save_dataset
from minflux_viewer.core.loader import build_localization_dataset
from minflux_viewer.core.script_files import write_script

WRITERS = ("api_directory", "dataset", "project", "api_package", "package", "project_package")
FOREIGN = b"another program's results"


def _dataset(name="channel"):
    return build_localization_dataset(name=name, x_nm=np.arange(4.), y_nm=np.arange(4.))


def _write(writer, target, *, overwrite=False):
    ds = _dataset()
    if writer.startswith("api_"):
        return save_dataset(ds, target, fmt="zarr_zip" if writer == "api_package" else "zarr")
    if writer == "dataset":
        return mz.write_minflux_zarr(ds, target, overwrite=overwrite)
    if writer == "project":
        return mz.write_minflux_zarr_project([ds, _dataset("second")], target, overwrite=overwrite)
    members = [ds, _dataset("second")] if writer == "project_package" else ds
    return mz.write_minflux_zarr_package(members, target, overwrite=overwrite)


def _target(tmp_path, writer):
    return tmp_path / ("out.zarr.zip" if "package" in writer else "out.zarr")


def _foreign(target, kind):
    """Deterministic second-process creation, never timing-based racing."""
    script = (
        "import sys\nfrom pathlib import Path\n"
        "p=Path(sys.argv[1])\nk=sys.argv[2]\n"
        "if k=='file':\n p.write_bytes(b\"another program's results\")\n"
        "elif k=='dangling':\n"
        " if sys.platform=='win32':\n"
        "  import subprocess\n"
        "  subprocess.run(['cmd','/c','mklink','/J',str(p),str(p.with_name('outside'))],check=True,capture_output=True)\n"
        " else:\n  p.symlink_to(p.with_name('outside'),target_is_directory=True)\n"
        "else:\n p.mkdir()\n"
        " if k=='nonempty':\n  (p/'results.bin').write_bytes(b\"another program's results\")\n"
    )
    subprocess.run([sys.executable, "-c", script, str(target), kind], check=True, timeout=30)


def _assert_foreign(target, kind):
    if kind == "dangling":
        assert os.path.lexists(target) and not target.with_name("outside").exists()
    elif kind == "file":
        assert target.read_bytes() == FOREIGN
    elif kind == "nonempty":
        assert {p.name: p.read_bytes() for p in target.iterdir()} == {"results.bin": FOREIGN}
    else:
        assert target.is_dir() and not list(target.iterdir())


def _late_destination(monkeypatch, writer, target, kind):
    if "package" in writer:
        real = mz.pack_minflux_zarr

        def pack(*args, **kwargs):
            result = real(*args, **kwargs)
            _foreign(target, kind)
            return result
        monkeypatch.setattr(mz, "pack_minflux_zarr", pack)
    else:
        name = "_validate_project" if writer == "project" else "_validate_store"
        real = getattr(mz, name)

        def validate(*args, **kwargs):
            result = real(*args, **kwargs)
            _foreign(target, kind)
            return result
        monkeypatch.setattr(mz, name, validate)


@pytest.mark.parametrize("writer", WRITERS)
@pytest.mark.parametrize("kind", ["file", "empty", "nonempty", "dangling"])
def test_zarr_refuses_late_destination(tmp_path, monkeypatch, writer, kind, directory_strategy):
    target = _target(tmp_path, writer)
    _late_destination(monkeypatch, writer, target, kind)
    with pytest.raises(FileExistsError):
        _write(writer, target)
    _assert_foreign(target, kind)
    assert sorted(p.name for p in tmp_path.iterdir()) == [target.name]


@pytest.mark.parametrize("writer", WRITERS)
def test_new_zarr_output_reopens(tmp_path, writer, directory_strategy):
    target = _target(tmp_path, writer)
    _write(writer, target)
    restored = mz.load_minflux_zarr_project(target)
    assert len(restored.datasets) == (2 if writer in {"project", "project_package"} else 1)
    for axis in ("loc_x", "loc_y"):
        np.testing.assert_array_equal(restored.datasets[0].attr[axis], _dataset().attr[axis])
    assert sorted(p.name for p in tmp_path.iterdir()) == [target.name]


@pytest.mark.parametrize("writer", ["dataset", "project", "package", "project_package"])
def test_explicit_zarr_replacement_remains_supported(tmp_path, writer):
    target = _target(tmp_path, writer)
    _foreign(target, "file" if "package" in writer else "nonempty")
    _write(writer, target, overwrite=True)
    assert mz.load_minflux_zarr_project(target).datasets
    assert sorted(p.name for p in tmp_path.iterdir()) == [target.name]


@pytest.mark.parametrize("writer", ["dataset", "project", "package", "project_package"])
def test_failed_zarr_publication_leaves_no_output_or_staging(tmp_path, monkeypatch, writer):
    target = _target(tmp_path, writer)

    def fail(*args):
        raise PermissionError("publication denied")
    monkeypatch.setattr(mz, "publish_new" if "package" in writer else "install_directory", fail)
    with pytest.raises(PermissionError, match="publication denied"):
        _write(writer, target)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("writer", ["dataset", "project"])
def test_failed_explicit_replacement_restores_the_original_store(tmp_path, monkeypatch, writer):
    target = _target(tmp_path, writer)
    _write(writer, target, overwrite=True)
    before = {p.relative_to(target): p.read_bytes() for p in target.rglob("*") if p.is_file()}
    real = os.rename

    def fail(stage, destination):
        if Path(destination) == target and ".tmp-" in Path(stage).name:
            raise PermissionError("publication denied")
        real(stage, destination)
    monkeypatch.setattr(mz.os, "rename", fail)
    with pytest.raises(PermissionError, match="publication denied"):
        _write(writer, target, overwrite=True)
    assert {p.relative_to(target): p.read_bytes() for p in target.rglob("*") if p.is_file()} == before
    assert sorted(p.name for p in tmp_path.iterdir()) == [target.name]


@pytest.mark.parametrize("writer", ["dataset", "project"])
def test_no_overwrite_never_updates_a_late_store_in_viewer_only_mode(tmp_path, monkeypatch, writer):
    target = _target(tmp_path, writer)
    real = Path.exists
    calls = []

    def exists(path):
        result = real(path)
        if path == target:
            calls.append(True)
            if len(calls) == 2:
                # The stat saw no destination; a different process creates it
                # before the following viewer-only dispatch can inspect it.
                _foreign(target, "nonempty")
        return result
    monkeypatch.setattr(Path, "exists", exists)
    write = mz.write_minflux_zarr_project if writer == "project" else mz.write_minflux_zarr
    ds = [_dataset(), _dataset("second")] if writer == "project" else _dataset()
    with pytest.raises(FileExistsError):
        write(ds, target, overwrite=False, viewer_only=True)
    _assert_foreign(target, "nonempty")
    assert sorted(p.name for p in tmp_path.iterdir()) == [target.name]


@pytest.fixture(params=["native", "reservation"])
def directory_strategy(request, monkeypatch):
    if request.param == "reservation":
        monkeypatch.setattr(ft, "_RENAME_REFUSES_EXISTING", False)
        if os.name == "nt":
            # Windows cannot rename over even our own empty reservation. Model
            # that POSIX operation here; real POSIX uses the actual os.rename.
            native = os.rename

            def posix_rename(stage, target):
                Path(stage).stat()
                if os.path.lexists(target):
                    if not os.path.isdir(target):
                        raise NotADirectoryError(errno.ENOTDIR, os.strerror(errno.ENOTDIR),
                                                 str(target))
                    Path(target).rmdir()   # refuses non-empty directories
                # POSIX has no transient access denial; the Windows file system
                # under this model does (a reader briefly holding a fresh file),
                # and the product retries it only in its native Windows mode.
                for delay in (*ft._DIRECTORY_RETRY_DELAYS, None):
                    try:
                        return native(stage, target)
                    except PermissionError as exc:
                        if delay is None or getattr(exc, "winerror", None) != 5:
                            raise
                        time.sleep(delay)
            monkeypatch.setattr(ft.os, "rename", posix_rename)
    return request.param


def _denial(code=5):
    error = PermissionError("directory move denied")
    error.winerror = code
    return error


def _deny_install(monkeypatch, target, *, failures, sleep):
    """Model Windows directory publication, leaving unrelated I/O alone."""
    moves = []
    real_rename, real_replace = os.rename, os.replace

    def move(operation, stage, destination):
        if Path(destination) == target:
            if operation is real_rename and os.path.lexists(target):
                raise FileExistsError(target)
            if ".tmp-" in Path(stage).name:
                moves.append((operation.__name__, Path(stage)))
                if len(moves) <= failures:
                    raise _denial()
        operation(stage, destination)

    monkeypatch.setattr(ft, "_RENAME_REFUSES_EXISTING", True)
    monkeypatch.setattr(ft, "sleep", sleep)
    monkeypatch.setattr(ft.os, "replace", lambda a, b: move(real_replace, a, b))
    monkeypatch.setattr(ft.os, "rename", lambda a, b: move(real_rename, a, b))
    return moves


@pytest.mark.parametrize("writer", ["dataset", "project"])
@pytest.mark.parametrize("overwrite", [False, True])
def test_transient_directory_denial_retries_only_the_validated_move(
    tmp_path, monkeypatch, writer, overwrite,
):
    target = _target(tmp_path, writer)
    if overwrite:
        target.mkdir()
        (target / "original").write_bytes(FOREIGN)
    waits = []
    moves = _deny_install(monkeypatch, target, failures=2, sleep=waits.append)
    _write(writer, target, overwrite=overwrite)
    assert len(waits) >= 2
    # Every install attempt, the first included, is the non-replacing rename.
    assert len(moves) >= 3 and {op for op, _ in moves} == {"rename"}
    assert len({stage for _, stage in moves}) == 1
    assert list(tmp_path.iterdir()) == [target]
    restored = mz.load_minflux_zarr_project(target)
    assert len(restored.datasets) == (2 if writer == "project" else 1)
    for ds in restored.datasets:
        np.testing.assert_array_equal(ds.attr["loc_x"], _dataset().attr["loc_x"])


def test_persistent_directory_denial_is_bounded_and_restores_original(tmp_path, monkeypatch):
    target = tmp_path / "out.zarr"
    target.mkdir()
    (target / "original").write_bytes(FOREIGN)
    waits = []
    attempts = _deny_install(monkeypatch, target, failures=100, sleep=waits.append)
    with pytest.raises(PermissionError, match="directory move denied"):
        _write("dataset", target, overwrite=True)
    # The install's full budget (a real denial of the restore may add waits).
    delays = list(ft._DIRECTORY_RETRY_DELAYS)
    assert waits[:len(delays)] == delays and sum(delays) <= 1.0
    assert len(attempts) == len(delays) + 1
    assert (target / "original").read_bytes() == FOREIGN
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.parametrize("overwrite", [False, True])
def test_late_writer_during_directory_retry_keeps_both_stores(tmp_path, monkeypatch, overwrite):
    target = tmp_path / "out.zarr"
    if overwrite:
        target.mkdir()
        (target / "original").write_bytes(b"old")

    def arrive(delay):
        target.mkdir()
        (target / "results.bin").write_bytes(FOREIGN)

    _deny_install(monkeypatch, target, failures=1, sleep=arrive)
    with pytest.raises(mz.MinfluxZarrError if overwrite else FileExistsError) as caught:
        _write("project", target, overwrite=overwrite)
    _assert_foreign(target, "nonempty")
    assert not list(tmp_path.glob(".*.tmp-*"))
    backups = list(tmp_path.glob(".*.backup-*"))
    assert len(backups) == int(overwrite)
    if overwrite:
        assert str(backups[0]) in str(caught.value)
        assert (backups[0] / "original").read_bytes() == b"old"


@pytest.mark.parametrize("windows,code,occupied", [
    (False, 5, False), (True, 32, False), (True, None, False), (True, 5, True),
])
def test_other_directory_denials_are_immediate(tmp_path, monkeypatch, windows, code, occupied):
    stage, target = tmp_path / "stage", tmp_path / "out"
    stage.mkdir()
    if occupied:
        target.mkdir()

    def fail(*args):
        raise _denial(code)

    monkeypatch.setattr(ft, "_RENAME_REFUSES_EXISTING", windows)
    monkeypatch.setattr(ft, "sleep", lambda delay: pytest.fail("unexpected retry"))
    monkeypatch.setattr(ft.os, "rename", fail)
    if occupied:
        # Windows may report a lock on the stage before the name collision; a
        # taken name can never be published to, and that is what is reported.
        with pytest.raises(FileExistsError) as caught:
            ft.move_staged_directory(stage, target)
        assert isinstance(caught.value.__cause__, PermissionError)
    else:
        with pytest.raises(PermissionError, match="directory move denied"):
            ft.move_staged_directory(stage, target)
    assert stage.is_dir() and target.exists() == occupied


def _tree(root):
    return {p.relative_to(root).as_posix(): p.read_bytes()
            for p in sorted(root.rglob("*")) if p.is_file()}


def _deny_moves(monkeypatch, hit, *, failures):
    """Deny the first *failures* renames for which hit(stage, destination) holds."""
    denied, waits = [], []
    real_rename = os.rename

    def rename(stage, destination):
        if hit(Path(stage), Path(destination)) and len(denied) < failures:
            denied.append(Path(stage))
            raise _denial()
        real_rename(stage, destination)

    monkeypatch.setattr(ft, "_RENAME_REFUSES_EXISTING", True)
    monkeypatch.setattr(ft, "sleep", waits.append)
    monkeypatch.setattr(ft.os, "rename", rename)
    return denied, waits


@pytest.mark.parametrize("writer", ["dataset", "project"])
@pytest.mark.parametrize("kind", [
    "file", "nonempty",
    pytest.param("empty", marks=pytest.mark.skipif(
        os.name != "nt", reason="POSIX rename may replace an empty directory, losing nothing")),
])
def test_name_taken_after_the_move_aside_is_never_replaced(tmp_path, monkeypatch, writer, kind):
    target = _target(tmp_path, writer)
    _write(writer, target, overwrite=True)
    (target / "original-marker").write_bytes(b"old")
    before, resolved = _tree(target), target.resolve()

    def then_arrive(real):
        def move(stage, destination):
            real(stage, destination)
            if Path(stage) == resolved and ".backup-" in Path(destination).name:
                _foreign(target, kind)          # another program takes the vacant name
        return move
    monkeypatch.setattr(os, "rename", then_arrive(os.rename))
    monkeypatch.setattr(os, "replace", then_arrive(os.replace))
    with pytest.raises(mz.MinfluxZarrError) as caught:
        _write(writer, target, overwrite=True)
    _assert_foreign(target, kind)
    backups = list(tmp_path.glob(".*.backup-*"))
    assert len(backups) == 1 and str(backups[0]) in str(caught.value)
    assert _tree(backups[0]) == before
    assert not list(tmp_path.glob(".*.tmp-*"))


@pytest.mark.parametrize("writer", ["dataset", "project"])
def test_move_aside_retries_a_transient_directory_denial(tmp_path, monkeypatch, writer):
    target = _target(tmp_path, writer)
    _write(writer, target, overwrite=True)
    (target / "original-marker").write_bytes(b"old")
    resolved = target.resolve()
    denied, waits = _deny_moves(
        monkeypatch, lambda s, d: s == resolved and ".backup-" in d.name, failures=2)
    _write(writer, target, overwrite=True)
    assert len(denied) == 2 and len(waits) >= 2     # real denials may add waits
    assert not (target / "original-marker").exists()
    assert len(mz.load_minflux_zarr_project(target).datasets) == (2 if writer == "project" else 1)
    assert list(tmp_path.iterdir()) == [target]


def _viewer_members(writer):
    """Members a processing-only update can match unambiguously (distinct raw data)."""
    if writer == "dataset":
        return [_dataset()]
    return [_dataset(), build_localization_dataset(
        name="second", x_nm=np.arange(4.) + 10.0, y_nm=np.arange(4.))]


def _save_for_viewer_update(writer, target):
    members = _viewer_members(writer)
    if writer == "project":
        return mz.write_minflux_zarr_project(members, target, overwrite=True)
    return mz.write_minflux_zarr(members[0], target, overwrite=True)


def _viewer_update(writer, target, z_scaling):
    members = _viewer_members(writer)
    for ds in members:
        ds.set_z_scaling_factor(z_scaling, source="manual (test)")
    if writer == "project":
        return mz.write_minflux_zarr_project(members, target, overwrite=True, viewer_only=True)
    return mz.write_minflux_zarr(members[0], target, overwrite=True, viewer_only=True)


_VIEWER_MOVES = {
    "staged": lambda s, d: d.name == "viewer" and ".viewer-tmp-" in str(s),
    "aside": lambda s, d: s.name == "viewer" and ".viewer.backup-" in d.name,
}


@pytest.mark.parametrize("writer", ["dataset", "project"])
@pytest.mark.parametrize("which", sorted(_VIEWER_MOVES))
def test_viewer_only_update_retries_a_transient_directory_denial(
    tmp_path, monkeypatch, writer, which,
):
    target = _target(tmp_path, writer)
    _save_for_viewer_update(writer, target)
    denied, waits = _deny_moves(monkeypatch, _VIEWER_MOVES[which], failures=2)
    _viewer_update(writer, target, 0.61)
    assert len(denied) == 2 and len(waits) >= 2     # real denials may add waits
    restored = mz.load_minflux_zarr_project(target)
    assert [ds.cali.z_scaling_factor for ds in restored.datasets] == \
        [0.61] * (2 if writer == "project" else 1)
    assert not [p for p in target.rglob(".viewer.backup-*")]
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.parametrize("which", sorted(_VIEWER_MOVES))
def test_viewer_only_update_persistent_denial_keeps_the_store(tmp_path, monkeypatch, which):
    target = tmp_path / "out.zarr"
    _save_for_viewer_update("dataset", target)
    before = _tree(target)
    denied, waits = _deny_moves(monkeypatch, _VIEWER_MOVES[which], failures=100)
    with pytest.raises(PermissionError, match="directory move denied"):
        _viewer_update("dataset", target, 0.61)
    delays = list(ft._DIRECTORY_RETRY_DELAYS)
    assert waits[:len(delays)] == delays and len(denied) == len(delays) + 1
    assert _tree(target) == before
    assert list(tmp_path.iterdir()) == [target]


_HOLD = ("import sys\nhandle = open(sys.argv[1], 'rb')\nprint('held', flush=True)\n"
         "sys.stdin.readline()\nhandle.close()\n")


@pytest.mark.skipif(os.name != "nt", reason="Windows directory-move denial")
@pytest.mark.parametrize("overwrite", [False, True])
def test_real_open_handle_denial_is_retried(tmp_path, monkeypatch, overwrite):
    """Another process holding a staged file open makes Windows deny the
    directory move with WinError 5; released during the first wait, it publishes."""
    target = tmp_path / "out.zarr"
    if overwrite:
        _write("dataset", target, overwrite=True)
    holders, waits = [], []
    real_validate, real_sleep = mz._validate_store, ft.sleep

    def validate(path, *args, **kwargs):
        result = real_validate(path, *args, **kwargs)
        if ".tmp-" in Path(path).name and not holders:
            holder = subprocess.Popen(
                [sys.executable, "-c", _HOLD, str(Path(path) / ".zattrs")],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
            holders.append(holder)
            assert holder.stdout.readline().strip() == "held"
        return result

    def sleep(delay):
        waits.append(delay)
        if len(waits) == 1:
            holders[0].communicate("release\n", timeout=30)
        real_sleep(delay)

    monkeypatch.setattr(mz, "_validate_store", validate)
    monkeypatch.setattr(ft, "sleep", sleep)
    try:
        _write("dataset", target, overwrite=overwrite)
    finally:
        for holder in holders:
            if holder.poll() is None:
                holder.kill()
                holder.wait(timeout=30)
    assert waits, "the held file did not deny the directory move"
    restored = mz.load_minflux_zarr_project(target)
    np.testing.assert_array_equal(restored.datasets[0].attr["loc_x"], _dataset().attr["loc_x"])
    assert list(tmp_path.iterdir()) == [target]


# -- Replacing one existing file: a sealed package, a script --------------------


def _pack(target):
    store = target.with_name("store.zarr")
    _write("dataset", store)
    mz.pack_minflux_zarr(store, target)
    shutil.rmtree(store)


_FILE_SAVES = {
    "package": lambda target: _write("package", target, overwrite=True),
    "pack": _pack,
    "script": lambda target: write_script(target, "print(2)\n"),
}


def _open_while_replaced(monkeypatch, target, which, *, times):
    """The first *times* that *target* is to be replaced, the old or the new file is open."""
    real, refused = os.replace, []

    def replace(source, destination):
        if Path(destination) != target or len(refused) >= times:
            return real(source, destination)
        with open(target if which == "old" else source, "rb"):
            try:
                return real(source, destination)
            except PermissionError as exc:
                refused.append(exc.winerror)
                raise

    monkeypatch.setattr(ft.os, "replace", replace)
    return refused


@pytest.mark.skipif(os.name != "nt", reason="Windows denies replacing an open file")
@pytest.mark.parametrize("save", sorted(_FILE_SAVES))
@pytest.mark.parametrize("which,code", [("old", 5), ("new", 32)])
def test_replacing_a_file_waits_for_a_brief_reader(tmp_path, monkeypatch, save, which, code):
    target = tmp_path / ("out.py" if save == "script" else "out.zarr.zip")
    target.write_bytes(b"old")
    refused = _open_while_replaced(monkeypatch, target, which, times=2)
    _FILE_SAVES[save](target)
    assert refused == [code, code]
    assert target.read_bytes() not in (b"", b"old")
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.skipif(os.name != "nt", reason="Windows denies replacing an open file")
def test_replacing_a_file_that_stays_open_fails_and_keeps_it(tmp_path, monkeypatch):
    target, waits = tmp_path / "out.py", []
    target.write_bytes(b"old")
    monkeypatch.setattr(ft, "sleep", waits.append)
    refused = _open_while_replaced(monkeypatch, target, "old", times=100)
    with pytest.raises(PermissionError):
        write_script(target, "print(2)\n")
    assert waits == list(ft._DIRECTORY_RETRY_DELAYS) and sum(waits) <= 1.0
    assert len(refused) == len(waits) + 1
    assert target.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.parametrize("change", ["replaced", "written to", "created", "stage"])
def test_a_waiting_replacement_never_takes_what_arrived_meanwhile(tmp_path, monkeypatch, change):
    stage, target, other = tmp_path / "stage", tmp_path / "out", tmp_path / "other"
    stage.write_bytes(b"prepared")
    if change != "created":
        target.write_bytes(b"old")
    real, attempts = os.replace, []

    def replace(source, destination):
        attempts.append(destination)
        if len(attempts) == 1:
            raise _denial()
        real(source, destination)

    def arrive(_delay):
        if change == "replaced":
            other.write_bytes(b"new")           # as long as the old file
            real(other, target)
        else:
            (stage if change == "stage" else target).write_bytes(FOREIGN)

    monkeypatch.setattr(ft, "_RENAME_REFUSES_EXISTING", True)
    monkeypatch.setattr(ft, "sleep", arrive)
    monkeypatch.setattr(ft.os, "replace", replace)
    with pytest.raises(PermissionError, match="move denied"):
        ft.replace_file(stage, target)
    assert len(attempts) == 1
    assert target.read_bytes() == {"replaced": b"new", "stage": b"old"}.get(change, FOREIGN)
    assert stage.read_bytes() == (FOREIGN if change == "stage" else b"prepared")


@pytest.mark.parametrize("windows,code,folder", [(False, 5, False), (True, None, False), (True, 5, True)])
def test_other_replacement_errors_are_immediate(tmp_path, monkeypatch, windows, code, folder):
    stage, target = tmp_path / "stage", tmp_path / "out"
    stage.write_bytes(b"prepared")
    if folder:
        target.mkdir()
    else:
        target.write_bytes(b"old")

    def fail(*args):
        raise _denial(code)

    monkeypatch.setattr(ft, "_RENAME_REFUSES_EXISTING", windows)
    monkeypatch.setattr(ft, "sleep", lambda delay: pytest.fail("unexpected retry"))
    monkeypatch.setattr(ft.os, "replace", fail)
    with pytest.raises(PermissionError, match="move denied"):
        ft.replace_file(stage, target)
    assert stage.read_bytes() == b"prepared"
    assert target.is_dir() if folder else target.read_bytes() == b"old"


def test_publish_new_directory_succeeds(tmp_path, directory_strategy):
    stage, target = tmp_path / "stage", tmp_path / "out"
    stage.mkdir()
    (stage / "prepared").write_bytes(b"complete")
    ft.publish_new_directory(stage, target)
    assert (target / "prepared").read_bytes() == b"complete"
    assert not stage.exists()


@pytest.mark.parametrize("kind", ["file", "empty", "nonempty"])
def test_publish_new_directory_refuses_foreign_names(tmp_path, directory_strategy, kind):
    stage, target = tmp_path / "stage", tmp_path / "out"
    stage.mkdir()
    (stage / "prepared").write_bytes(b"complete")
    _foreign(target, kind)
    with pytest.raises(FileExistsError):
        ft.publish_new_directory(stage, target)
    _assert_foreign(target, kind)
    assert (stage / "prepared").read_bytes() == b"complete"


def test_directory_publish_failure_removes_its_empty_reservation(tmp_path, monkeypatch):
    monkeypatch.setattr(ft, "_RENAME_REFUSES_EXISTING", False)
    stage, target = tmp_path / "stage", tmp_path / "out"
    stage.mkdir()

    def fail(*args):
        raise PermissionError("publication denied")
    monkeypatch.setattr(ft.os, "rename", fail)
    with pytest.raises(PermissionError, match="publication denied"):
        ft.publish_new_directory(stage, target)
    assert stage.is_dir() and not target.exists()


def test_populated_reservation_is_never_deleted(tmp_path, monkeypatch):
    monkeypatch.setattr(ft, "_RENAME_REFUSES_EXISTING", False)
    stage, target = tmp_path / "stage", tmp_path / "out"
    stage.mkdir()

    def fail_after_population(*args):
        (target / "results.bin").write_bytes(FOREIGN)
        raise OSError(errno.ENOTEMPTY, "reservation now contains another writer's data")
    monkeypatch.setattr(ft.os, "rename", fail_after_population)
    with pytest.raises(OSError, match="reservation now contains"):
        ft.publish_new_directory(stage, target)
    _assert_foreign(target, "nonempty")
    assert stage.is_dir()


@pytest.mark.parametrize("writer", WRITERS)
def test_dangling_output_link_is_refused_without_writing_through_it(tmp_path, writer):
    target = _target(tmp_path, writer)
    outside = tmp_path / "outside"
    if os.name == "nt":
        subprocess.run(["cmd", "/c", "mklink", "/J", str(target), str(outside)],
                       check=True, capture_output=True)
    else:
        target.symlink_to(outside, target_is_directory=True)
    with pytest.raises(FileExistsError):
        _write(writer, target)
    assert os.path.lexists(target) and not outside.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == [target.name]


@pytest.mark.parametrize("kind", ["file", "empty", "nonempty"])
def test_unpack_refuses_late_destination(tmp_path, monkeypatch, kind):
    import zipfile

    source = mz.write_minflux_zarr(_dataset(), tmp_path / "source.zarr")
    package = mz.pack_minflux_zarr(source)
    output = tmp_path / "unpacked"
    output.mkdir()
    target = output / source.name
    real = zipfile.ZipFile.extractall

    def extract(archive, *args, **kwargs):
        result = real(archive, *args, **kwargs)
        _foreign(target, kind)
        return result
    monkeypatch.setattr(zipfile.ZipFile, "extractall", extract)
    with pytest.raises(FileExistsError):
        mz.unpack_minflux_zarr(package, output)
    _assert_foreign(target, kind)
    assert sorted(p.name for p in output.iterdir()) == [target.name]


# -- Which directory a save moves, undoes and removes --------------------------

_WINDOWS_EMPTY = pytest.mark.skipif(
    os.name != "nt", reason="POSIX rename may replace an empty directory, losing nothing")
_SWAP = (
    "import os, shutil, sys\nfrom pathlib import Path\n"
    "p, safe, kind = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]\n"
    "os.rename(p, safe)\n"
    "if kind == 'file':\n    p.write_bytes(b\"another program's results\")\n"
    "elif kind == 'clone':\n"
    "    shutil.copytree(safe, p)\n"
    "    nested = sorted(q.relative_to(p).as_posix() for q in p.rglob('*')\n"
    "                    if q.is_file() and '/' in q.relative_to(p).as_posix())\n"
    "    victim = p / nested[0]\n"
    "    info = victim.stat()\n"
    "    victim.write_bytes(b'#' * info.st_size)\n"
    "    os.utime(victim, ns=(info.st_atime_ns, info.st_mtime_ns))\n"
    "else:\n    p.mkdir()\n    (p / 'results.bin').write_bytes(b\"another program's results\")\n"
)
_HOLD_FOR = ("import sys, time\nhandle = open(sys.argv[1], 'rb')\nprint('held', flush=True)\n"
             "time.sleep(float(sys.argv[2]))\nhandle.close()\n")


def _swap(source, safe, kind):
    """A second process moves *source* to its own name and puts its own data there."""
    subprocess.run([sys.executable, "-c", _SWAP, str(source), str(safe), kind],
                   check=True, timeout=30)


def _hold(path, seconds=None):
    """A second process holding *path* open, for *seconds* or until released."""
    script, extra = (_HOLD, []) if seconds is None else (_HOLD_FOR, [str(seconds)])
    holder = subprocess.Popen([sys.executable, "-c", script, str(path), *extra],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    assert holder.stdout.readline().strip() == "held"
    return holder


def _release(holder):
    if holder.poll() is None:
        holder.communicate("release\n", timeout=30)


def _sub(tree, prefix):
    """The files of *tree* below the store-relative directory *prefix*."""
    prefix = prefix.rstrip("/") + "/"
    return {key[len(prefix):]: value for key, value in tree.items() if key.startswith(prefix)}


def _outside(tree, rel):
    """The files of *tree* outside *rel*, its backups, discarded copies and
    notes of unresolved updates."""
    return {key: value for key, value in tree.items()
            if key != rel and not key.startswith(rel + "/")
            and ".viewer.backup-" not in key and ".viewer.discard-" not in key
            and ".viewer.unresolved-" not in key}


def _note(target, *expected):
    """The one note an unresolved update left in the store, naming *expected*."""
    notes = list(Path(target).glob(".viewer.unresolved-*.txt"))
    assert len(notes) == 1, notes
    text = notes[0].read_text(encoding="utf-8")
    for item in expected:
        assert str(item) in text
    return notes[0]


def _member_copy(member, tmp_path):
    """A standalone copy of a project member, which opens on its own."""
    copy = tmp_path / "member-copy.zarr"
    shutil.copytree(member, copy)
    return copy


def _raw(tree):
    return {key: value for key, value in tree.items()
            if not any(part == "viewer" or part.startswith(".viewer.") for part in key.split("/"))}


def _no_scratch_left(tmp_path):
    assert not list(tmp_path.rglob(".*tmp-*")), "staging left behind"
    assert not list(tmp_path.rglob(".viewer.discard-*")), "discarded viewer group left behind"


def _second_save(mode, writer, target):
    if mode == "overwrite":
        return _write(writer, target, overwrite=True)
    return _viewer_update(writer, target, 0.39)


def _aside(mode, resolved):
    """The move of the old store (complete overwrite) or of a viewer group (update)."""
    if mode == "overwrite":
        return lambda s, d: s == resolved and ".backup-" in d.name
    return _VIEWER_MOVES["aside"]


def _assert_only_source_replaced(tmp_path, target, before, source, safe, kind):
    """*source* holds the other program's data, its original is intact at *safe*
    and nothing else in the store changed."""
    resolved = target.resolve()
    _assert_foreign(source, kind)
    rel = "" if source == resolved else source.relative_to(resolved).as_posix()
    assert _tree(safe) == (_sub(before, rel) if rel else before)
    if rel:
        assert _outside(_tree(target), rel) == _outside(before, rel)
    assert not list(tmp_path.rglob("*.backup-*"))
    _no_scratch_left(tmp_path)


@pytest.mark.parametrize("writer", ["dataset", "project"])
@pytest.mark.parametrize("mode", ["overwrite", "viewer"])
@pytest.mark.parametrize("kind", ["file", "nonempty"])
def test_move_aside_retry_never_takes_a_replaced_source(tmp_path, monkeypatch, writer, mode, kind):
    """During a retry wait another program moves the old store (or viewer group)
    to its own name and puts its own data at the original one; no retry may
    move, or later delete, that data."""
    target = _target(tmp_path, writer)
    _save_for_viewer_update(writer, target)
    resolved, before, safe = target.resolve(), _tree(target), tmp_path / "kept-elsewhere"
    hit, denied, real_rename = _aside(mode, resolved), [], os.rename

    def rename(stage, destination):
        if hit(Path(stage), Path(destination)) and not denied:
            denied.append(Path(stage))
            raise _denial()
        real_rename(stage, destination)

    def sleep(delay):
        if not os.path.lexists(safe):
            _swap(denied[0], safe, kind)

    monkeypatch.setattr(ft, "_RENAME_REFUSES_EXISTING", True)
    monkeypatch.setattr(ft, "sleep", sleep)
    monkeypatch.setattr(ft.os, "rename", rename)
    with pytest.raises(OSError, match="replaced by another program") as caught:
        _second_save(mode, writer, target)
    _assert_only_source_replaced(tmp_path, target, before, denied[0], safe, kind)
    assert type(caught.value).__name__ == "DirectoryChangedError"


@pytest.mark.parametrize("writer", ["dataset", "project"])
@pytest.mark.parametrize("mode", ["overwrite", "viewer"])
@pytest.mark.parametrize("kind", ["file", "nonempty"])
def test_source_replaced_at_the_moment_of_the_move_is_put_back(
    tmp_path, monkeypatch, writer, mode, kind,
):
    target = _target(tmp_path, writer)
    _save_for_viewer_update(writer, target)
    resolved, before, safe = target.resolve(), _tree(target), tmp_path / "kept-elsewhere"
    hit, swapped, real_rename = _aside(mode, resolved), [], os.rename

    def rename(stage, destination):
        if hit(Path(stage), Path(destination)) and not swapped:
            swapped.append(Path(stage))
            _swap(Path(stage), safe, kind)        # after every check, before the rename
        real_rename(stage, destination)

    monkeypatch.setattr(ft.os, "rename", rename)
    with pytest.raises(OSError, match="replaced") as caught:
        _second_save(mode, writer, target)
    _assert_only_source_replaced(tmp_path, target, before, swapped[0], safe, kind)
    assert type(caught.value).__name__ == "DirectoryChangedError"


@pytest.mark.parametrize("writer", ["dataset", "project"])
@pytest.mark.parametrize("mode", ["overwrite", "viewer"])
@pytest.mark.parametrize("kind", ["file", "nonempty"])
def test_source_replaced_while_the_save_is_staged_is_refused(
    tmp_path, monkeypatch, writer, mode, kind,
):
    target = _target(tmp_path, writer)
    _save_for_viewer_update(writer, target)
    resolved, before, safe = target.resolve(), _tree(target), tmp_path / "kept-elsewhere"
    source = resolved if mode == "overwrite" else resolved / "viewer"
    if mode == "overwrite":
        hook = "_validate_project" if writer == "project" else "_validate_store"
    else:
        hook = "_preserve_unknown_viewer_content"   # after the update read the group
    real = getattr(mz, hook)

    def staged(*args, **kwargs):
        result = real(*args, **kwargs)
        if not os.path.lexists(safe):
            _swap(source, safe, kind)
        return result

    monkeypatch.setattr(mz, hook, staged)
    with pytest.raises(OSError, match="replaced by another program") as caught:
        _second_save(mode, writer, target)
    _assert_only_source_replaced(tmp_path, target, before, source, safe, kind)
    assert type(caught.value).__name__ == "DirectoryChangedError"


@pytest.mark.parametrize("writer", ["dataset", "project"])
@pytest.mark.parametrize("kind", ["file", "nonempty", pytest.param("empty", marks=_WINDOWS_EMPTY)])
def test_overwrite_never_takes_a_store_created_during_the_save(tmp_path, monkeypatch, writer, kind):
    target = _target(tmp_path, writer)
    _late_destination(monkeypatch, writer, target, kind)
    with pytest.raises(OSError) as caught:
        _write(writer, target, overwrite=True)
    if os.name == "nt":
        assert isinstance(caught.value, FileExistsError)
    _assert_foreign(target, kind)
    assert sorted(p.name for p in tmp_path.iterdir()) == [target.name]


_LOCATIONS = {
    "dataset": ("dataset", "viewer"),
    "project-root": ("project", "viewer"),
    "project-member": ("project", "datasets/d000001/viewer"),
}


@pytest.mark.parametrize("location", sorted(_LOCATIONS))
@pytest.mark.parametrize("kind", ["file", "nonempty", pytest.param("empty", marks=_WINDOWS_EMPTY)])
@pytest.mark.parametrize("timing", ["after-move-aside", "during-install-retry"])
def test_viewer_rollback_keeps_a_name_another_program_took(
    tmp_path, monkeypatch, location, kind, timing,
):
    """Another program takes a viewer group's name once the old group has moved
    aside: the failed update keeps its data, keeps the old group at the backup it
    reports, restores every other group and the store does not reopen silently."""
    writer, rel = _LOCATIONS[location]
    target = _target(tmp_path, writer)
    _save_for_viewer_update(writer, target)
    resolved, before = target.resolve(), _tree(target)
    taken, arrived, real_rename = resolved / rel, [], os.rename

    def arrive():
        if not arrived:
            arrived.append(True)
            _foreign(taken, kind)

    if timing == "after-move-aside":
        def rename(stage, destination):
            real_rename(stage, destination)
            if Path(stage) == taken and ".viewer.backup-" in Path(destination).name:
                arrive()
    else:
        def rename(stage, destination):
            if Path(destination) == taken and ".viewer-tmp-" in str(stage) and not arrived:
                raise _denial()
            real_rename(stage, destination)
        monkeypatch.setattr(ft, "_RENAME_REFUSES_EXISTING", True)
        monkeypatch.setattr(ft, "sleep", lambda delay: arrive())
    monkeypatch.setattr(ft.os, "rename", rename)
    with pytest.raises(mz.MinfluxZarrError) as caught:
        _viewer_update(writer, target, 0.39)
    _assert_foreign(taken, kind)
    backups = list(taken.parent.glob(".viewer.backup-*"))
    assert len(backups) == 1 and str(backups[0]) in str(caught.value)
    assert _tree(backups[0]) == _sub(before, rel)
    assert _outside(_tree(target), rel) == _outside(before, rel)
    _note(target, backups[0])
    _no_scratch_left(tmp_path)
    with pytest.raises(mz.MinfluxZarrError, match="could not be completed or undone"):
        mz.load_minflux_zarr_project(target)


def test_project_rollback_continues_past_a_viewer_it_cannot_move(tmp_path, monkeypatch):
    """The root install fails and member 1's new group can be neither moved nor
    removed: every other group is still restored, nothing is half-deleted, and
    the mixed project does not reopen."""
    target = tmp_path / "out.zarr"
    _save_for_viewer_update("project", target)
    resolved, before = target.resolve(), _tree(target)
    member1 = resolved / "datasets" / "d000001" / "viewer"
    real_rename, real_rmtree, installed = os.rename, shutil.rmtree, []

    def rename(stage, destination):
        stage, destination = Path(stage), Path(destination)
        if destination == resolved / "viewer" and ".viewer-tmp-" in str(stage):
            raise _denial()                             # the root install never succeeds
        if stage == member1 and installed:
            raise _denial()                             # nor can member 1's new group move
        real_rename(stage, destination)
        if destination == member1 and ".viewer-tmp-" in str(stage):
            installed.append(True)

    def rmtree(path, *args, **kwargs):
        if Path(path) == member1:
            raise _denial(32)
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(ft, "_RENAME_REFUSES_EXISTING", True)
    monkeypatch.setattr(ft, "sleep", lambda delay: None)
    monkeypatch.setattr(ft.os, "rename", rename)
    monkeypatch.setattr(shutil, "rmtree", rmtree)
    with pytest.raises(mz.MinfluxZarrError, match="still holds") as caught:
        _viewer_update("project", target, 0.39)
    monkeypatch.undo()
    after = _tree(target)
    assert _raw(after) == _raw(before)
    for rel in ("viewer", "datasets/d000000/viewer"):
        assert _sub(after, rel) == _sub(before, rel)
    backups = list(member1.parent.glob(".viewer.backup-*"))
    assert len(backups) == 1 and str(backups[0]) in str(caught.value)
    assert _tree(backups[0]) == _sub(before, "datasets/d000001/viewer")
    assert isinstance(caught.value.__cause__, PermissionError)
    _note(target, member1, backups[0])
    _no_scratch_left(tmp_path)
    # Member 1 holds this update's complete processing state, not part of it.
    assert mz.load_minflux_zarr(_member_copy(member1.parent, tmp_path)).cali.z_scaling_factor == 0.39
    for load in (mz.load_minflux_zarr_project, lambda path: mz.load_minflux_zarr(member1.parent)):
        with pytest.raises(mz.MinfluxZarrError, match="could not be completed or undone"):
            load(target)


@pytest.mark.parametrize("persistent", [False, True])
def test_denied_restore_is_retried_and_a_lost_viewer_never_opens_silently(
    tmp_path, monkeypatch, persistent,
):
    target = tmp_path / "out.zarr"
    _save_for_viewer_update("project", target)
    resolved, before = target.resolve(), _tree(target)
    member0 = resolved / "datasets" / "d000000" / "viewer"
    real_rename, denied = os.rename, []

    def rename(stage, destination):
        stage, destination = Path(stage), Path(destination)
        if destination == resolved / "viewer" and ".viewer-tmp-" in str(stage):
            raise _denial()                             # the root install fails
        if (destination == member0 and ".viewer.backup-" in stage.name
                and (persistent or len(denied) < 2)):
            denied.append(stage)
            raise _denial()                             # restoring member 0 is denied too
        real_rename(stage, destination)

    monkeypatch.setattr(ft, "_RENAME_REFUSES_EXISTING", True)
    monkeypatch.setattr(ft, "sleep", lambda delay: None)
    monkeypatch.setattr(ft.os, "rename", rename)
    if not persistent:
        with pytest.raises(PermissionError, match="directory move denied"):
            _viewer_update("project", target, 0.39)
        assert len(denied) == 2 and _tree(target) == before
        _no_scratch_left(tmp_path)
        return
    with pytest.raises(mz.MinfluxZarrError, match="could not be restored") as caught:
        _viewer_update("project", target, 0.39)
    monkeypatch.undo()
    after = _tree(target)
    assert not member0.exists()
    backups = list(member0.parent.glob(".viewer.backup-*"))
    assert len(backups) == 1 and str(backups[0]) in str(caught.value)
    assert _tree(backups[0]) == _sub(before, "datasets/d000000/viewer")
    assert _outside(after, "datasets/d000000/viewer") == _outside(before, "datasets/d000000/viewer")
    _note(target, member0, backups[0])
    with pytest.raises(mz.MinfluxZarrError, match="d000000"):
        mz.load_minflux_zarr_project(target)


def _assert_leftovers_reported(tmp_path, target, error, *, expected):
    left = [p for p in tmp_path.iterdir() if p != target]
    if expected:
        assert left, "the held staging directory should have been left in place"
    for path in left:
        assert "tmp-" in path.name
        if sys.version_info >= (3, 11):
            assert any(str(path) in note for note in getattr(error, "__notes__", []))


@pytest.mark.skipif(os.name != "nt", reason="Windows open-file denial")
@pytest.mark.parametrize("writer", ["api_directory", "dataset", "project"])
@pytest.mark.parametrize("kind", ["file", "empty", "nonempty"])
@pytest.mark.parametrize("hold", [0.25, None], ids=["brief", "persistent"])
def test_staging_cleanup_never_masks_a_taken_name(tmp_path, monkeypatch, writer, kind, hold):
    """A reader holds a staged file while another program takes the name: the
    caller still gets FileExistsError, and a staging directory that cannot be
    removed is reported, not raised in its place."""
    target = _target(tmp_path, writer)
    name = "_validate_project" if writer == "project" else "_validate_store"
    real, holders = getattr(mz, name), []

    def validate(path, *args, **kwargs):
        result = real(path, *args, **kwargs)
        holders.append(_hold(Path(path) / ".zattrs", hold))
        _foreign(target, kind)
        return result

    monkeypatch.setattr(mz, name, validate)
    try:
        with pytest.raises(FileExistsError) as caught:
            _write(writer, target)
    finally:
        for holder in holders:
            _release(holder)
    _assert_foreign(target, kind)
    _assert_leftovers_reported(tmp_path, target, caught.value, expected=hold is None)


@pytest.mark.parametrize("writer", ["dataset", "project"])
def test_unremovable_staging_is_reported_without_masking_the_error(tmp_path, monkeypatch, writer):
    target = _target(tmp_path, writer)
    name = "_validate_project" if writer == "project" else "_validate_store"
    real_validate, real_rmdir, staged = getattr(mz, name), os.rmdir, []

    def validate(*args, **kwargs):
        result = real_validate(*args, **kwargs)
        _foreign(target, "nonempty")
        staged.append(True)
        return result

    def rmdir(path, *args, **kwargs):
        if staged and ".tmp-" in Path(path).name:     # only the final clean-up
            raise PermissionError(errno.EACCES, "staging held open", str(path))
        return real_rmdir(path, *args, **kwargs)

    monkeypatch.setattr(mz, name, validate)
    monkeypatch.setattr(ft.os, "rmdir", rmdir)
    with pytest.raises(FileExistsError) as caught:
        _write(writer, target)
    monkeypatch.undo()
    _assert_foreign(target, "nonempty")
    _assert_leftovers_reported(tmp_path, target, caught.value, expected=True)


@pytest.mark.skipif(os.name != "nt", reason="Windows open-file denial")
def test_real_locks_during_project_rollback_never_leave_a_silently_mixed_project(
    tmp_path, monkeypatch,
):
    """Real readers hold the staged root group and member 1's installed group:
    rollback goes on past member 1 instead of half-deleting it, and the
    project does not reopen with mixed calibration."""
    target = tmp_path / "out.zarr"
    _save_for_viewer_update("project", target)
    resolved, before = target.resolve(), _tree(target)
    member1 = resolved / "datasets" / "d000001" / "viewer"
    holders = []
    real_preserve, real_rename = mz._preserve_unknown_viewer_content, os.rename

    def preserve(existing, staged, **kwargs):
        result = real_preserve(existing, staged, **kwargs)
        if Path(existing) == resolved / "viewer":
            holders.append(_hold(Path(staged) / ".zgroup"))   # the root never installs
        return result

    def rename(stage, destination):
        real_rename(stage, destination)
        if Path(destination) == member1 and ".viewer-tmp-" in str(stage):
            holders.append(_hold(member1 / ".zattrs"))      # member 1's new group is held

    monkeypatch.setattr(mz, "_preserve_unknown_viewer_content", preserve)
    monkeypatch.setattr(ft.os, "rename", rename)
    try:
        with pytest.raises(mz.MinfluxZarrError, match="still holds") as caught:
            _viewer_update("project", target, 0.39)
    finally:
        for holder in holders:
            _release(holder)
    monkeypatch.undo()
    after = _tree(target)
    assert len(holders) == 2 and _raw(after) == _raw(before)
    for rel in ("viewer", "datasets/d000000/viewer"):
        assert _sub(after, rel) == _sub(before, rel)
    backups = list(member1.parent.glob(".viewer.backup-*"))
    assert len(backups) == 1 and str(backups[0]) in str(caught.value)
    assert _tree(backups[0]) == _sub(before, "datasets/d000001/viewer")
    _note(target, member1, backups[0])
    _assert_leftovers_reported(tmp_path, target, caught.value, expected=False)
    assert mz.load_minflux_zarr(_member_copy(member1.parent, tmp_path)).cali.z_scaling_factor == 0.39
    with pytest.raises(mz.MinfluxZarrError, match="could not be completed or undone"):
        mz.load_minflux_zarr_project(target)


@pytest.mark.parametrize("mode", ["overwrite", "viewer"])
def test_a_committed_save_is_not_reported_failed_by_its_cleanup(tmp_path, monkeypatch, caplog, mode):
    """The old store or group cannot be moved to its discard name: the save
    stands, and the backup stays complete under its own name and is logged."""
    target = tmp_path / "out.zarr"
    _save_for_viewer_update("dataset", target)
    before = _tree(target)
    real_rename = os.rename

    def rename(stage, destination):
        if ".backup-" in Path(stage).name and ".discard-" in Path(destination).name:
            raise PermissionError(errno.EACCES, "backup held open", str(stage))
        return real_rename(stage, destination)

    monkeypatch.setattr(ft.os, "rename", rename)
    with caplog.at_level(logging.WARNING, logger=ft.__name__):
        _second_save(mode, "dataset", target)
    monkeypatch.undo()
    restored = mz.load_minflux_zarr_project(target).datasets[0]
    if mode == "viewer":
        assert restored.cali.z_scaling_factor == 0.39
    backups = [*tmp_path.glob(".*.backup-*"), *target.glob(".viewer.backup-*")]
    assert len(backups) == 1 and str(backups[0]) in caplog.text
    assert _tree(backups[0]) == (before if mode == "overwrite" else _sub(before, "viewer"))


def test_cleanup_never_removes_a_backup_another_program_replaced(tmp_path, monkeypatch):
    target = tmp_path / "out.zarr"
    _save_for_viewer_update("dataset", target)
    resolved, safe = target.resolve(), tmp_path / "kept-elsewhere"
    real_rename, backups = os.rename, []

    def rename(stage, destination):
        real_rename(stage, destination)
        stage, destination = Path(stage), Path(destination)
        if stage == resolved and ".backup-" in destination.name:
            backups.append(destination)
        elif destination == resolved and backups:
            _swap(backups[0], safe, "nonempty")         # someone replaces the backup

    monkeypatch.setattr(ft.os, "rename", rename)
    _write("dataset", target, overwrite=True)
    monkeypatch.undo()
    _assert_foreign(backups[0], "nonempty")
    assert mz.load_minflux_zarr_project(target).datasets


def _generations(target):
    import zarr

    root = zarr.open_group(str(target), mode="r")
    found = {"root": root["viewer"].attrs.get(mz.GENERATION_ATTR)}
    for key in sorted(root["datasets"].group_keys()) if "datasets" in root else []:
        member = root["datasets"][key]
        found[key] = member["viewer"].attrs.get(mz.GENERATION_ATTR) if "viewer" in member else None
    return found


def _set_generation(group, value):
    """Mark a viewer group as another save's; None removes the mark from it and
    from its payload groups, as stores written before generations have none."""
    import zarr

    if value is not None:
        zarr.open_group(str(group), mode="a").attrs[mz.GENERATION_ATTR] = value
        return
    for marked in [Path(group), *(p.parent for p in Path(group).glob("*/.zattrs"))]:
        attrs = zarr.open_group(str(marked), mode="a").attrs
        if mz.GENERATION_ATTR in attrs:
            del attrs[mz.GENERATION_ATTR]


@pytest.mark.parametrize("writer", ["dataset", "project"])
def test_each_save_marks_all_its_viewer_groups_with_one_generation(tmp_path, writer):
    target = _target(tmp_path, writer)
    seen = []
    for save in (_save_for_viewer_update, lambda w, t: _viewer_update(w, t, 0.39),
                 lambda w, t: _write(w, t, overwrite=True)):
        save(writer, target)
        values = set(_generations(target).values())
        assert len(values) == 1 and None not in values and not values & set(seen)
        seen += values


def test_project_with_processing_state_from_different_saves_is_refused(tmp_path):
    target = tmp_path / "out.zarr"
    _save_for_viewer_update("project", target)
    _set_generation(target / "datasets" / "d000001" / "viewer", "another-save")
    with pytest.raises(mz.MinfluxZarrError, match="different saves.*d000001"):
        mz.load_minflux_zarr_project(target)


def test_project_whose_processing_state_is_missing_is_refused_with_its_backup(tmp_path):
    target = tmp_path / "out.zarr"
    _save_for_viewer_update("project", target)
    shutil.rmtree(target / "datasets" / "d000000" / "viewer")
    with pytest.raises(mz.MinfluxZarrError, match="d000000"):
        mz.load_minflux_zarr_project(target)
    os.rename(target / "viewer", target / ".viewer.backup-0123")
    with pytest.raises(mz.MinfluxZarrError, match=re.escape(".viewer.backup-0123")):
        mz.load_minflux_zarr_project(target)


def test_projects_written_before_generations_still_open_and_update(tmp_path):
    target = tmp_path / "out.zarr"
    _save_for_viewer_update("project", target)
    for group in [target / "viewer", *(target / "datasets").glob("*/viewer")]:
        _set_generation(group, None)
    assert len(mz.load_minflux_zarr_project(target).datasets) == 2
    _viewer_update("project", target, 0.39)
    restored = mz.load_minflux_zarr_project(target).datasets
    assert [ds.cali.z_scaling_factor for ds in restored] == [0.39, 0.39]
    for group in [target / "viewer", *(target / "datasets").glob("*/viewer")]:
        _set_generation(group, None)
    shutil.rmtree(target / "datasets" / "d000001" / "viewer")   # as earlier versions allowed
    assert len(mz.load_minflux_zarr_project(target).datasets) == 2


def test_dataset_without_viewer_is_refused_only_while_a_backup_holds_it(tmp_path):
    target = tmp_path / "out.zarr"
    _save_for_viewer_update("dataset", target)
    backup = target / ".viewer.backup-0123"
    os.rename(target / "viewer", backup)
    for load in (mz.load_minflux_zarr_project, mz.load_minflux_zarr):
        with pytest.raises(mz.MinfluxZarrError, match=re.escape(".viewer.backup-0123")):
            load(target)
    shutil.rmtree(backup)
    assert len(mz.load_minflux_zarr_project(target).datasets) == 1


def test_move_refuses_a_directory_replaced_since_it_was_recorded(tmp_path):
    stage, target = tmp_path / "stage", tmp_path / "out"
    stage.mkdir()
    (stage / "prepared").write_bytes(b"complete")
    recorded = ft.pin_directory(stage)
    _swap(stage, tmp_path / "kept-elsewhere", "nonempty")
    for move in (ft.install_directory, ft.move_aside):
        with pytest.raises(ft.DirectoryChangedError, match="replaced by another program"):
            move(stage, target, recorded)
        _assert_foreign(stage, "nonempty")
        assert not os.path.lexists(target)
    assert (tmp_path / "kept-elsewhere" / "prepared").read_bytes() == b"complete"


def test_denied_move_is_not_retried_without_a_file_id(tmp_path, monkeypatch):
    stage, target = tmp_path / "stage", tmp_path / "out"
    stage.mkdir()

    def fail(*args):
        raise _denial()

    monkeypatch.setattr(ft, "_RENAME_REFUSES_EXISTING", True)
    monkeypatch.setattr(ft, "_identity", lambda info: None)
    monkeypatch.setattr(ft, "sleep", lambda delay: pytest.fail("retried without identity"))
    monkeypatch.setattr(ft.os, "rename", fail)
    with pytest.raises(PermissionError, match="directory move denied"):
        ft.move_staged_directory(stage, target)
    assert stage.is_dir() and not target.exists()


def _fat_renames(monkeypatch):
    """Model FAT/exFAT: a renamed directory gets a new file ID of its own, while
    the entries inside it keep theirs."""
    renamed, real_rename, real_identity = set(), os.rename, ft._identity

    def rename(source, destination):
        moved = os.lstat(source).st_ino
        real_rename(source, destination)
        renamed.add(moved)

    def identity(info):
        own = real_identity(info)
        return None if own is None else (*own, info.st_ino in renamed)

    monkeypatch.setattr(ft.os, "rename", rename)
    monkeypatch.setattr(ft, "_identity", identity)


def test_moved_directory_whose_file_id_changes_is_recognised_by_its_entries(tmp_path, monkeypatch):
    """FAT/exFAT can give a directory a new file ID when it is renamed."""
    stage, target = tmp_path / "stage", tmp_path / "a-much-longer-directory-name"
    stage.mkdir()
    (stage / "prepared").write_bytes(b"complete")
    _fat_renames(monkeypatch)
    ft.move_staged_directory(stage, target)
    assert (target / "prepared").read_bytes() == b"complete" and not stage.exists()
    aside = tmp_path / "aside"
    ft.move_aside(target, aside, ft.pin_directory(target))
    assert (aside / "prepared").read_bytes() == b"complete" and not target.exists()


# -- Ownership is established before anything is moved back or removed -------


def _staged_move(mode):
    """The install of this save's prepared store or viewer group."""
    if mode == "viewer":
        return lambda stage: ".viewer-tmp-" in str(stage)
    return lambda stage: ".tmp-" in stage.name


@pytest.mark.parametrize("writer", ["dataset", "project"])
@pytest.mark.parametrize("mode", ["new", "overwrite", "viewer"])
def test_a_name_replaced_right_after_the_install_is_left_to_its_new_owner(
    tmp_path, monkeypatch, writer, mode,
):
    """Another program moves the just-installed store or group away and puts
    its own data at the public name before the install is checked. That data
    stays there, the previous state stays at the reported backup, and nothing
    is moved into this save's staging or deleted."""
    target = _target(tmp_path, writer)
    if mode != "new":
        _save_for_viewer_update(writer, target)
    resolved, before = target.resolve(), (_tree(target) if mode != "new" else {})
    safe, taken, staged, real_rename = tmp_path / "kept-elsewhere", [], _staged_move(mode), os.rename

    def rename(stage, destination):
        real_rename(stage, destination)
        if staged(Path(stage)) and not taken:
            taken.append(Path(destination))
            _swap(Path(destination), safe, "nonempty")

    monkeypatch.setattr(ft.os, "rename", rename)
    with pytest.raises((OSError, mz.MinfluxZarrError)) as caught:
        if mode == "viewer":
            _viewer_update(writer, target, 0.39)
        else:
            _write(writer, target, overwrite=mode == "overwrite")
    monkeypatch.undo()
    public = taken[0]
    _assert_foreign(public, "nonempty")
    assert safe.is_dir() and any(safe.iterdir())       # what was installed, now the other program's
    if mode == "new":
        assert isinstance(caught.value, ft.DirectoryChangedError)
        assert "left in place" in str(caught.value)
    elif mode == "overwrite":
        backups = list(tmp_path.glob(".*.backup-*"))
        assert len(backups) == 1 and str(backups[0]) in str(caught.value)
        assert _tree(backups[0]) == before
    else:
        rel = public.relative_to(resolved).as_posix()
        backups = list(public.parent.glob(".viewer.backup-*"))
        assert len(backups) == 1 and str(backups[0]) in str(caught.value)
        assert _tree(backups[0]) == _sub(before, rel)
        assert _outside(_tree(target), rel) == _outside(before, rel)
        _note(target, public, backups[0])
        with pytest.raises(mz.MinfluxZarrError, match="could not be completed or undone"):
            mz.load_minflux_zarr_project(target)
    _no_scratch_left(tmp_path)


def _clone_of(tree):
    """*tree* as the 'clone' swap leaves it: one nested file overwritten with
    as many other bytes, its time kept."""
    victim = sorted(key for key in tree if "/" in key)[0]
    return {**tree, victim: b"#" * len(tree[victim])}


@pytest.mark.parametrize("writer", ["dataset", "project"])
@pytest.mark.parametrize("mode", ["overwrite", "viewer"])
@pytest.mark.parametrize("timing", ["at-the-move", "during-retry"])
def test_a_same_listing_replacement_with_a_reused_file_id_is_never_taken(
    tmp_path, monkeypatch, writer, mode, timing,
):
    """The old store or group is replaced by a copy with the same names, kinds,
    sizes and times at every level but other data, whose own file ID is also
    reported as the original's (ID reuse). The entries' file IDs still differ,
    so nothing is moved or deleted and the copy stays where it was put."""
    target = _target(tmp_path, writer)
    _save_for_viewer_update(writer, target)
    resolved, before, safe = target.resolve(), _tree(target), tmp_path / "kept-elsewhere"
    hit, real_rename, real_identity = _aside(mode, resolved), os.rename, ft._identity
    reused, swapped, denied = {}, [], []

    def replace(source):
        original = os.lstat(source).st_ino
        _swap(source, safe, "clone")
        reused[os.lstat(source).st_ino] = original
        swapped.append(source)

    def identity(info):
        own = real_identity(info)
        return own if own is None else (own[0], own[1], reused.get(own[2], own[2]))

    def rename(stage, destination):
        stage, destination = Path(stage), Path(destination)
        if hit(stage, destination) and not swapped:
            if timing == "at-the-move":
                replace(stage)                          # after every check
            elif not denied:
                denied.append(stage)
                raise _denial()
        real_rename(stage, destination)

    def sleep(delay):
        if denied and not swapped:
            replace(denied[0])

    monkeypatch.setattr(ft, "_RENAME_REFUSES_EXISTING", True)
    monkeypatch.setattr(ft, "_identity", identity)
    monkeypatch.setattr(ft, "sleep", sleep)
    monkeypatch.setattr(ft.os, "rename", rename)
    with pytest.raises(ft.DirectoryChangedError, match="replaced by another program"):
        _second_save(mode, writer, target)
    monkeypatch.undo()
    source = swapped[0]
    rel = "" if source == resolved else source.relative_to(resolved).as_posix()
    original = _sub(before, rel) if rel else before
    assert _tree(source) == _clone_of(original)
    assert _tree(safe) == original
    if rel:
        assert _outside(_tree(target), rel) == _outside(before, rel)
    assert not list(tmp_path.rglob("*.backup-*"))
    _no_scratch_left(tmp_path)


@pytest.mark.parametrize("change", ["file", "extension"])
@pytest.mark.parametrize("timing", ["before-the-rollback", "before-the-install-check"])
def test_rollback_keeps_an_installed_group_another_program_changed(
    tmp_path, monkeypatch, change, timing,
):
    """Another program writes into member 1's newly installed group, before the
    root install fails or before that install is even checked: the group is
    neither moved nor removed, its backup and every other group are as before,
    and the project does not open."""
    target = tmp_path / "out.zarr"
    _save_for_viewer_update("project", target)
    resolved, before = target.resolve(), _tree(target)
    member1 = resolved / "datasets" / "d000001" / "viewer"
    real_rename = os.rename

    def write_into_member1():
        if change == "file":
            (member1 / "concurrent").write_bytes(FOREIGN)
        else:
            (member1 / "extension").mkdir()
            (member1 / "extension" / "results.bin").write_bytes(FOREIGN)

    def rename(stage, destination):
        stage, destination = Path(stage), Path(destination)
        if destination == resolved / "viewer" and ".viewer-tmp-" in str(stage):
            if timing == "before-the-rollback":
                write_into_member1()
            raise PermissionError(errno.EACCES, "root install refused", str(stage))
        real_rename(stage, destination)
        if (destination == member1 and ".viewer-tmp-" in str(stage)
                and timing == "before-the-install-check"):
            write_into_member1()

    monkeypatch.setattr(ft.os, "rename", rename)
    expected = "still holds" if timing == "before-the-rollback" else "could not be restored"
    with pytest.raises(mz.MinfluxZarrError, match=expected) as caught:
        _viewer_update("project", target, 0.39)
    monkeypatch.undo()
    foreign = member1 / ("concurrent" if change == "file" else "extension/results.bin")
    assert foreign.read_bytes() == FOREIGN
    after = _tree(target)
    assert _raw(after) == _raw(before)
    for rel in ("viewer", "datasets/d000000/viewer"):
        assert _sub(after, rel) == _sub(before, rel)
    backups = list(member1.parent.glob(".viewer.backup-*"))
    assert len(backups) == 1 and str(backups[0]) in str(caught.value)
    assert _tree(backups[0]) == _sub(before, "datasets/d000001/viewer")
    _note(target, member1, backups[0])
    _no_scratch_left(tmp_path)
    with pytest.raises(mz.MinfluxZarrError, match="could not be completed or undone"):
        mz.load_minflux_zarr_project(target)


def test_removal_retry_never_removes_what_replaced_the_directory(tmp_path, monkeypatch):
    """A reader briefly holds a file; during the wait another program puts its
    own directory at the name. The next attempt checks again and keeps it."""
    path = tmp_path / ".viewer.discard-0123"
    (path / "sub").mkdir(parents=True)
    (path / "a").write_bytes(b"ours")
    (path / "sub" / "b").write_bytes(b"ours too")
    recorded = ft.pin_directory(path)
    real_unlink, safe, failed = os.unlink, tmp_path / "kept-elsewhere", []

    def unlink(item, *args, **kwargs):
        if not failed:
            failed.append(item)
            raise _denial(32)
        return real_unlink(item, *args, **kwargs)

    def wait(delay):
        if not os.path.lexists(safe):
            _swap(path, safe, "nonempty")

    monkeypatch.setattr(ft, "_RENAME_REFUSES_EXISTING", True)
    monkeypatch.setattr(ft.os, "unlink", unlink)
    monkeypatch.setattr(ft.time, "sleep", wait)
    message = ft.discard_directory(path, recorded)
    monkeypatch.undo()
    assert failed and message is not None and str(path) in message
    _assert_foreign(path, "nonempty")
    assert _tree(safe) == {"a": b"ours", "sub/b": b"ours too"}


def test_removal_keeps_what_another_program_adds_while_it_runs(tmp_path, monkeypatch):
    path = tmp_path / "group"
    (path / "sub").mkdir(parents=True)
    (path / "a").write_bytes(b"ours")
    (path / "sub" / "b").write_bytes(b"ours too")
    recorded = ft.pin_directory(path)
    late, real_unlink = path / "sub" / "late.bin", os.unlink

    def unlink(item, *args, **kwargs):
        real_unlink(item, *args, **kwargs)
        if not late.exists():
            late.write_bytes(FOREIGN)

    monkeypatch.setattr(ft.os, "unlink", unlink)
    message = ft.discard_directory(path, recorded)
    monkeypatch.undo()
    assert message is not None and str(path) in message
    assert late.read_bytes() == FOREIGN


def test_retire_keeps_a_directory_another_program_added_to(tmp_path):
    path, discard = tmp_path / ".viewer.backup-0123", tmp_path / ".viewer.discard-0123"
    path.mkdir()
    (path / "ours").write_bytes(b"old")
    recorded = ft.pin_directory(path)
    (path / "results.bin").write_bytes(FOREIGN)
    message = ft.retire_directory(path, recorded, discard)
    assert message is not None and str(path) in message
    assert _tree(path) == {"ours": b"old", "results.bin": FOREIGN}
    assert not os.path.lexists(discard)


def test_staging_with_another_programs_data_is_kept(tmp_path, caplog):
    staging = ft.StagingDirectory(tmp_path, ".out.tmp-")
    with caplog.at_level(logging.WARNING, logger=ft.__name__):
        with staging as temp:
            (temp / "prepared").mkdir()
            (temp / "prepared" / "chunk").write_bytes(b"ours")
            staging.seal()
            (temp / "prepared" / "results.bin").write_bytes(FOREIGN)
    assert (temp / "prepared" / "results.bin").read_bytes() == FOREIGN
    assert str(temp) in caplog.text


@pytest.mark.parametrize("writer", ["dataset", "project"])
@pytest.mark.parametrize("mode", ["overwrite", "viewer"])
@pytest.mark.parametrize("backup_is", ["substituted", "missing"])
def test_a_substituted_backup_is_never_restored(tmp_path, monkeypatch, writer, mode, backup_is):
    """After the old store or group moved aside, another program replaces or
    moves away the backup and the install fails. Nothing is published in its
    place, the error says which happened to the original, and a group missing
    as a result never opens as if it had no processing state."""
    target = _target(tmp_path, writer)
    _save_for_viewer_update(writer, target)
    resolved, before, safe = target.resolve(), _tree(target), tmp_path / "kept-elsewhere"
    hit, staged, real_rename, backups = _aside(mode, resolved), _staged_move(mode), os.rename, []

    def rename(stage, destination):
        stage, destination = Path(stage), Path(destination)
        if backups and staged(stage):
            if not os.path.lexists(safe):
                if backup_is == "substituted":     # someone replaces the checked backup
                    _swap(backups[0][1], safe, "nonempty")
                else:                              # someone moves it away
                    real_rename(backups[0][1], safe)
            raise PermissionError(errno.EACCES, "install refused", str(stage))
        real_rename(stage, destination)
        if hit(stage, destination) and not backups:
            backups.append((stage, destination))

    monkeypatch.setattr(ft.os, "rename", rename)
    with pytest.raises(mz.MinfluxZarrError, match="could not be restored") as caught:
        _second_save(mode, writer, target)
    monkeypatch.undo()
    source, backup = backups[0]
    assert str(backup) in str(caught.value)
    if backup_is == "substituted":
        assert "replaced by another program" in str(caught.value)
        _assert_foreign(backup, "nonempty")
    else:
        assert f"{backup} is gone" in str(caught.value)
        assert not os.path.lexists(backup)
    assert not os.path.lexists(source)
    rel = "" if source == resolved else source.relative_to(resolved).as_posix()
    assert _tree(safe) == (_sub(before, rel) if rel else before)
    if rel:
        assert _outside(_tree(target), rel) == _outside(before, rel)
        _note(target, source, backup)
        with pytest.raises(mz.MinfluxZarrError, match="could not be completed or undone"):
            mz.load_minflux_zarr_project(target)
    _no_scratch_left(tmp_path)


@pytest.mark.parametrize("writer", ["dataset", "project"])
def test_a_store_read_while_another_save_completes_is_one_save(tmp_path, monkeypatch, writer):
    """A processing-only update completes in the middle of a read, after the
    (first) dataset's calibration was read: the reader notices and reads
    again, so every group it returns is from the new save."""
    target = _target(tmp_path, writer)
    _save_for_viewer_update(writer, target)
    _viewer_update(writer, target, 0.70)
    real, done = mz._read_attr_store, []

    def read_attr_store(parent, name, *args):
        if name == "derived" and not done:
            done.append(True)
            _viewer_update(writer, target, 0.39)
        return real(parent, name, *args)

    monkeypatch.setattr(mz, "_read_attr_store", read_attr_store)
    restored = mz.load_minflux_zarr_project(target).datasets
    assert done
    assert [ds.cali.z_scaling_factor for ds in restored] == [0.39] * len(restored)


def test_a_project_read_across_a_completed_save_is_read_again(tmp_path, monkeypatch):
    """The save completes between the two members, after member 0 was read."""
    target = tmp_path / "out.zarr"
    _save_for_viewer_update("project", target)
    _viewer_update("project", target, 0.70)
    real, seen = mz._dataset_from_node, []

    def member(*args, **kwargs):
        result = real(*args, **kwargs)
        seen.append(result.cali.z_scaling_factor)
        if len(seen) == 1:
            _viewer_update("project", target, 0.39)
        return result

    monkeypatch.setattr(mz, "_dataset_from_node", member)
    restored = mz.load_minflux_zarr_project(target).datasets
    assert seen[0] == 0.70 and len(seen) >= 3
    assert [ds.cali.z_scaling_factor for ds in restored] == [0.39, 0.39]


def _move_viewer_away_and_back(target):
    """What an update that is begun and rolled back does to the store directory.

    The wait puts the renames in a later tick of the file-system clock than
    the store's previous change (see the format notes on time resolution).
    """
    time.sleep(0.05)
    os.rename(target / "viewer", target / ".viewer.backup-0123")
    os.rename(target / ".viewer.backup-0123", target / "viewer")


def _while_metadata_is_read(monkeypatch, action):
    """Run *action* each time a load reads the dataset's ``viewer/metadata`` payload."""
    real = mz._read_payload

    def read_payload(parent, name, default, check=None):
        if name == "metadata" and check is not None:
            action()
        return real(parent, name, default, check)

    monkeypatch.setattr(mz, "_read_payload", read_payload)


def test_a_read_during_which_the_store_changed_is_read_again(tmp_path, monkeypatch):
    """An update begins and is rolled back while a payload is read: the
    groups' saves still agree, but the store changed, so it is read again."""
    target = tmp_path / "out.zarr"
    _save_for_viewer_update("dataset", target)
    _viewer_update("dataset", target, 0.70)
    real_open, calls, opens = mz._open_root, [], []

    def once():
        calls.append(True)
        if len(calls) == 1:
            _move_viewer_away_and_back(target)

    def open_root(source):
        opens.append(source)
        return real_open(source)

    _while_metadata_is_read(monkeypatch, once)
    monkeypatch.setattr(mz, "_open_root", open_root)
    assert mz.load_minflux_zarr(target).cali.z_scaling_factor == 0.70
    assert len(calls) == 2 and len(opens) == 2


def test_a_store_that_keeps_changing_while_it_is_read_is_refused(tmp_path, monkeypatch):
    from types import SimpleNamespace

    target = tmp_path / "out.zarr"
    _save_for_viewer_update("dataset", target)
    waits = []
    _while_metadata_is_read(monkeypatch, lambda: _move_viewer_away_and_back(target))
    monkeypatch.setattr(mz, "time", SimpleNamespace(sleep=waits.append))
    with pytest.raises(mz.MinfluxZarrError, match="changed while it was being read"):
        mz.load_minflux_zarr(target)
    assert waits == list(mz._READ_RETRY_DELAYS)


def test_recovery_guidance_names_kept_copies_without_promising_them(tmp_path):
    """A complete copy, an incomplete one and a group being removed lie beside
    a missing member group: the refusal says which copy looks complete and
    from which save, never suggests the one being removed, and promises
    nothing."""
    target = tmp_path / "out.zarr"
    _save_for_viewer_update("project", target)
    member0 = target / "datasets" / "d000000"
    shutil.copytree(member0 / "viewer", member0 / ".viewer.backup-complete")
    (member0 / ".viewer.backup-partial").mkdir()
    for name in (".zattrs", ".zgroup"):
        shutil.copy2(member0 / "viewer" / name, member0 / ".viewer.backup-partial" / name)
    shutil.copytree(member0 / "viewer", member0 / ".viewer.discard-leftover")
    shutil.rmtree(member0 / "viewer")
    with pytest.raises(mz.MinfluxZarrError, match="different saves") as caught:
        mz.load_minflux_zarr_project(target)
    message = str(caught.value)
    assert ".viewer.backup-complete (looks complete, save" in message
    assert ".viewer.backup-partial (incomplete" in message
    assert ".viewer.discard-" not in message and "restores" not in message


@pytest.mark.parametrize("content", [b"[1, 2]", b"\"text\"", b"not json", b"\xff\xfe\x00"])
@pytest.mark.parametrize("where", [".zattrs", "state/.zattrs"])
def test_recovery_guidance_survives_anything_at_a_backup_name(tmp_path, where, content):
    """What another program put at a backup name is reported as incomplete; it
    never replaces the refusal with an unrelated error."""
    target = tmp_path / "out.zarr"
    _save_for_viewer_update("dataset", target)
    kept = target / ".viewer.backup-foreign"
    shutil.copytree(target / "viewer", kept)
    (kept / where).write_bytes(content)
    shutil.rmtree(target / "viewer")
    before = _tree(target)
    with pytest.raises(mz.MinfluxZarrError, match=r"\.viewer\.backup-foreign \(incomplete"):
        mz.load_minflux_zarr_project(target)
    assert _tree(target) == before


def test_a_completed_update_whose_old_group_cannot_be_removed_still_opens(
    tmp_path, monkeypatch, caplog,
):
    target = tmp_path / "out.zarr"
    _save_for_viewer_update("dataset", target)
    real_unlink = os.unlink

    def unlink(item, *args, **kwargs):
        if ".viewer.discard-" in str(item):
            raise PermissionError(errno.EACCES, "held", str(item))
        return real_unlink(item, *args, **kwargs)

    monkeypatch.setattr(ft.os, "unlink", unlink)
    with caplog.at_level(logging.WARNING, logger=ft.__name__):
        _viewer_update("dataset", target, 0.39)
    monkeypatch.undo()
    left = list(target.glob(".viewer.discard-*"))
    assert len(left) == 1 and str(left[0]) in caplog.text
    assert not list(target.glob(".viewer.backup-*"))
    assert mz.load_minflux_zarr_project(target).datasets[0].cali.z_scaling_factor == 0.39


def test_a_project_member_is_not_updated_on_its_own(tmp_path):
    target = tmp_path / "out.zarr"
    _save_for_viewer_update("project", target)
    before = _tree(target)
    ds = _viewer_members("project")[1]
    ds.set_z_scaling_factor(0.39, source="manual (test)")
    with pytest.raises(mz.MinfluxZarrError, match="dataset of the project"):
        mz.update_minflux_zarr_viewer(ds, target / "datasets" / "d000001")
    assert _tree(target) == before
    _no_scratch_left(tmp_path)
    assert len(mz.load_minflux_zarr_project(target).datasets) == 2
    # A store that merely sits in a folder named "datasets" is a store of its own.
    alone = tmp_path / "datasets" / "alone.zarr"
    mz.write_minflux_zarr(_dataset(), alone)
    mz.update_minflux_zarr_viewer(_dataset(), alone)
    assert mz.load_minflux_zarr(alone).prop.num_loc == 4


@pytest.mark.parametrize("writer", ["dataset", "project"])
@pytest.mark.parametrize("mode", ["overwrite", "viewer"])
def test_a_store_an_unresolved_update_left_is_not_saved_over(tmp_path, writer, mode):
    """What an update that could neither complete nor be undone kept in the
    store, here another program's data at the group's name and a kept copy,
    survives every later save until the note is removed."""
    target = _target(tmp_path, writer)
    _save_for_viewer_update(writer, target)
    payload = b"another program's results"
    (target / "viewer" / "results.bin").write_bytes(payload)
    kept = target / ".viewer.backup-0123456789abcdef"
    shutil.copytree(target / "viewer", kept)
    note = target / ".viewer.unresolved-0123456789abcdef.txt"
    note.write_text("An update could not be completed or undone.\n", encoding="utf-8")
    before = _tree(target)
    with pytest.raises(mz.MinfluxZarrError, match="remove the note first"):
        if mode == "viewer":
            _viewer_update(writer, target, 0.41)
        else:
            _save_for_viewer_update(writer, target)
    assert _tree(target) == before
    _no_scratch_left(tmp_path)
    note.unlink()
    shutil.rmtree(kept)
    if mode == "viewer":
        _viewer_update(writer, target, 0.41)
        assert mz.load_minflux_zarr_project(target).datasets[0].cali.z_scaling_factor == 0.41
    else:
        _save_for_viewer_update(writer, target)
        assert not (target / "viewer" / "results.bin").exists()
    _no_scratch_left(tmp_path)


def test_a_package_save_keeps_what_another_program_adds_to_its_staging(
    tmp_path, monkeypatch, caplog,
):
    """Once the package is packed, its staging folder is removed only while it
    holds nothing but what was prepared; otherwise it is kept and reported."""
    target = tmp_path / "out.zarr.zip"
    real_publish, added = mz.publish_new, []

    def publish(stage, destination):
        extra = Path(stage).parent / "results.bin"
        extra.write_bytes(b"another program's results")
        added.append(extra)
        real_publish(stage, destination)

    monkeypatch.setattr(mz, "publish_new", publish)
    with caplog.at_level(logging.WARNING, logger=ft.__name__):
        mz.write_minflux_zarr_package(_dataset(), target, overwrite=False)
    assert mz.load_minflux_zarr(target).prop.num_loc == 4
    (extra,) = added
    assert extra.read_bytes() == b"another program's results"
    assert str(extra.parent) in caplog.text
    # Without another program's data, nothing of the staging folder is left.
    monkeypatch.setattr(mz, "publish_new", real_publish)
    mz.write_minflux_zarr_package(_dataset(), tmp_path / "second.zarr.zip", overwrite=False)
    assert not list(tmp_path.glob(".second.zarr.zip.tmp-*"))


def test_a_payload_group_marked_with_another_save_is_refused(tmp_path):
    """A payload group without a mark may have been added by another program;
    one marked with a different save is from a different save."""
    target = tmp_path / "out.zarr"
    _save_for_viewer_update("dataset", target)
    _set_generation(target / "viewer" / "state", "another-save")
    with pytest.raises(mz.MinfluxZarrError, match="different saves.*viewer/state"):
        mz.load_minflux_zarr(target)


@pytest.mark.parametrize("writer", ["dataset", "project"])
def test_every_processing_group_carries_its_save(tmp_path, writer):
    target = _target(tmp_path, writer)
    seen: set = set()
    for save in (_save_for_viewer_update, lambda w, t: _viewer_update(w, t, 0.39)):
        save(writer, target)
        marks = {}
        for attrs in target.rglob(".zattrs"):
            parts = attrs.parent.relative_to(target).as_posix().split("/")
            if "viewer" in parts and parts.index("viewer") >= len(parts) - 2:
                marks["/".join(parts)] = json.loads(attrs.read_text()).get(mz.GENERATION_ATTR)
        values = set(marks.values())
        assert len(values) == 1 and None not in values and not values & seen, marks
        assert any(key.endswith("viewer/state") or key.endswith("viewer/project") for key in marks)
        seen |= values
