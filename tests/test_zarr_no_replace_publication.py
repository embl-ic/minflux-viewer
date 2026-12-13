"""Zarr saves refuse late destinations without losing another writer's data."""

import errno
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from minflux_viewer.core import file_transactions as ft
from minflux_viewer.core import minflux_zarr as mz
from minflux_viewer.core.dataset_io import save_dataset
from minflux_viewer.core.loader import build_localization_dataset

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
    monkeypatch.setattr(mz, "publish_new" if "package" in writer else "publish_new_directory", fail)
    with pytest.raises(PermissionError, match="publication denied"):
        _write(writer, target)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("writer", ["dataset", "project"])
def test_failed_explicit_replacement_restores_the_original_store(tmp_path, monkeypatch, writer):
    target = _target(tmp_path, writer)
    _write(writer, target, overwrite=True)
    before = {p.relative_to(target): p.read_bytes() for p in target.rglob("*") if p.is_file()}
    real = os.replace

    def fail(stage, destination):
        if Path(destination) == target and ".tmp-" in Path(stage).name:
            raise PermissionError("publication denied")
        real(stage, destination)
    monkeypatch.setattr(mz.os, "replace", fail)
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
                Path(target).rmdir()       # refuses non-empty directories
                native(stage, target)
            monkeypatch.setattr(ft.os, "rename", posix_rename)
    return request.param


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
