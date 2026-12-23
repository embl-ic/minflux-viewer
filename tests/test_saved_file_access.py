"""What the viewer saves has the access rights of its folder, and a failed save leaves nothing behind.

Everything is prepared in a hidden folder and then moved, and a moved file or
folder keeps its rights. A folder made for its owner alone (tempfile.mkdtemp,
also on Windows since Python 3.12.4) therefore gave files that nobody else
could open on a shared drive.
"""

import os
import shutil
import stat
import subprocess
import tempfile
import uuid
from pathlib import Path

import numpy as np
import pytest

from minflux_viewer.core import minflux_zarr as mz
from minflux_viewer.core.batch_processing import run_batch
from minflux_viewer.core.dataset_io import save_dataset
from minflux_viewer.core.file_transactions import make_staging_directory
from minflux_viewer.core.loader import build_localization_dataset
from minflux_viewer.core.save import save_processed
from minflux_viewer.core.script_files import write_script


def _dataset(name="channel"):
    return build_localization_dataset(name=name, x_nm=np.arange(4.), y_nm=np.arange(4.))


@pytest.fixture
def folder():
    """A folder with the rights of the temporary directory it is in.

    Not tmp_path: pytest makes that for its owner alone, and there a file that
    only its owner may open looks like every other file.
    """
    made = Path(tempfile.gettempdir()) / f"mfv-access-{uuid.uuid4().hex[:8]}"
    made.mkdir()
    yield made
    shutil.rmtree(made, ignore_errors=True)


def _rights(path):
    """The access rights of *path* in a form that can be compared."""
    if os.name != "nt":
        return oct(stat.S_IMODE(path.stat().st_mode))
    listed = subprocess.run(["icacls", str(path)], check=True, capture_output=True, timeout=30).stdout
    lines = listed.replace(os.fsencode(str(path)), b"").splitlines()
    return sorted(line.strip() for line in lines if b":(" in line)


def _batch(folder):
    source = folder / "source.npy"
    save_dataset(_dataset(), source)
    return Path(run_batch([source], folder / "out", lambda ds, params, check: None, operation="copy@1")[0]["output_dir"])


def _processing_only(folder):
    target = folder / "out.zarr"
    mz.write_minflux_zarr(_dataset(), target)
    mz.write_minflux_zarr(_dataset(), target, viewer_only=True)
    return target / "viewer"


def _script(folder):
    write_script(folder / "script.py", "print(1)\n")
    return folder / "script.py"


SAVES = {
    "npy": lambda folder: save_dataset(_dataset(), folder / "out.npy"),
    "csv": lambda folder: save_dataset(_dataset(), folder / "out.csv"),
    "zarr": lambda folder: mz.write_minflux_zarr(_dataset(), folder / "out.zarr"),
    "zarr processing only": _processing_only,
    "zarr project": lambda folder: mz.write_minflux_zarr_project([_dataset(), _dataset("b")], folder / "out.zarr"),
    "zarr package": lambda folder: mz.write_minflux_zarr_package([_dataset()], folder / "out.zarr.zip"),
    "batch": _batch,
    "script": _script,
}


@pytest.mark.parametrize("save", SAVES)
def test_a_save_gets_the_access_rights_of_its_folder(folder, save):
    result = SAVES[save](folder)
    for number, saved in enumerate(result if isinstance(result, list) else [result]):
        ordinary = saved.parent / f"ordinary-{number}"
        if saved.is_dir():
            ordinary.mkdir()
        else:
            ordinary.write_bytes(b"")
        expected = _rights(ordinary)
        assert expected and _rights(saved) == expected, saved.name


@pytest.mark.skipif(os.name != "nt", reason="elsewhere a file takes no rights from the folder it was made in")
def test_the_comparison_sees_a_file_that_only_its_owner_may_open(folder):
    private, ordinary = Path(tempfile.mkdtemp(dir=folder)), folder / "ordinary"
    ordinary.mkdir()
    if _rights(private) == _rights(ordinary):
        pytest.skip("this Python, or this temporary directory, makes no owner-only folders")
    for made in (private, ordinary):
        (made / f"{made.name}.txt").write_bytes(b"")
        os.rename(made / f"{made.name}.txt", folder / f"{made.name}.txt")
    assert _rights(folder / f"{private.name}.txt") != _rights(folder / "ordinary.txt")


@pytest.mark.skipif(os.name != "nt", reason="elsewhere a file takes no rights from the folder it was made in")
@pytest.mark.parametrize("name", ["out.npy", "out.csv", "out.zarr.zip", "out.py"])
def test_saving_again_corrects_a_file_that_only_its_owner_may_open(folder, name):
    private, ordinary, saved = Path(tempfile.mkdtemp(dir=folder)), folder / "ordinary", folder / name
    ordinary.write_bytes(b"")
    (private / name).write_bytes(b"")
    os.rename(private / name, saved)
    if _rights(saved) == _rights(ordinary):
        pytest.skip("this Python, or this temporary directory, makes no owner-only folders")
    if name == "out.py":
        write_script(saved, "print(1)\n")
    elif name == "out.zarr.zip":
        mz.write_minflux_zarr_package([_dataset()], saved)
    else:
        save_processed(_dataset(), data_path=saved, fmt=saved.suffix[1:])
    assert saved.stat().st_size > 0
    assert _rights(saved) == _rights(ordinary)


def test_staging_folders_are_new_and_beside_their_destination(tmp_path):
    made = {make_staging_directory(tmp_path, ".out.tmp-") for _ in range(20)}
    assert len(made) == 20 == len(list(tmp_path.iterdir()))
    assert all(path.parent == tmp_path and path.name.startswith(".out.tmp-") for path in made)


class _Stopped(Exception):
    pass


def _stopped_after_one():
    yield _dataset()
    raise _Stopped


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("save", ["store", "project", "package", "stopped project"])
def test_a_save_that_fails_during_preparation_leaves_nothing(tmp_path, monkeypatch, caplog, save, existing):
    """Before publication, and therefore before the prepared contents are recorded."""
    target = tmp_path / ("out.zarr.zip" if save == "package" else "out.zarr")
    writer = {"store": lambda: mz.write_minflux_zarr(_dataset(), target),
              "project": lambda: mz.write_minflux_zarr_project([_dataset(), _dataset("b")], target),
              "package": lambda: mz.write_minflux_zarr_package([_dataset()], target),
              "stopped project": lambda: mz.write_minflux_zarr_project(_stopped_after_one(), target)}[save]
    if existing:
        (mz.write_minflux_zarr_package([_dataset("old")], target) if save == "package"
         else mz.write_minflux_zarr(_dataset("old"), target))
    before = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*"))
    if save != "stopped project":
        def fail(*_args, **_kwargs):
            raise _Stopped
        monkeypatch.setattr(mz, "_validate_store", fail)
    with pytest.raises(_Stopped):
        writer()
    assert sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*")) == before
    assert not caplog.records
