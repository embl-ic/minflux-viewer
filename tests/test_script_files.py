"""Source classification never executes code; failed encoding preserves files."""

from pathlib import Path

import pytest

from minflux_viewer.core.script_files import read_script, script_kind, write_script


@pytest.mark.parametrize(("source", "kind"), [
    ("print('import mfv') # mfv.data.active()", "Generic Python"),
    ('"""\n# minflux-viewer: macro\n"""', "Generic Python"),
    ("import mfv as viewer", "MINFLUX Viewer Python"),
    ("from minflux_viewer.api.io import load", "MINFLUX Viewer Python"),
    ("mfv.data.active()", "MINFLUX Viewer Python"),
    ("# minflux-viewer: script\nif (", "MINFLUX Viewer Python"),
    ("if (", "Python (type undetermined)"),
])
def test_classification(source, kind):
    assert script_kind(source) == kind


def test_changed_encoding_declaration_controls_saved_bytes(tmp_path):
    path = tmp_path / "source.py"
    original = "# coding: latin-1\nname = 'Müller'\n"
    path.write_bytes(original.encode("latin-1"))
    text, encoding = read_script(path)
    edited = text.replace("latin-1", "utf-8") + "emoji = '🔬'\n"
    write_script(path, edited, encoding=encoding)
    assert path.read_bytes() == edited.encode("utf-8")


def test_failed_encoding_does_not_truncate_existing_script(tmp_path):
    path = tmp_path / "source.py"
    path.write_bytes(b"original")
    with pytest.raises(UnicodeError):
        write_script(path, "# coding: ascii\ntext = 'é'\n")
    assert path.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("replace_fails", [False, True])
def test_staging_cleanup_denial_cannot_override_the_save_outcome(tmp_path, monkeypatch, replace_fails):
    import os

    path = tmp_path / "probe.py"
    path.write_text("original", encoding="utf-8")
    rmdir = os.rmdir

    def deny_stage(path_to_remove, *args, **kwargs):
        if Path(path_to_remove).name.startswith(".probe.py."):
            raise PermissionError("stage removal denied")
        return rmdir(path_to_remove, *args, **kwargs)

    monkeypatch.setattr(os, "rmdir", deny_stage)
    if replace_fails:
        def fail(*args):
            raise OSError("replacement denied")

        monkeypatch.setattr(os, "replace", fail)
        with pytest.raises(OSError, match="replacement denied"):
            write_script(path, "replacement")
        assert path.read_text(encoding="utf-8") == "original"
    else:
        assert write_script(path, "replacement") == "utf-8"
        assert path.read_text(encoding="utf-8") == "replacement"
        stages = list(tmp_path.glob(".probe.py.*"))
        assert len(stages) == 1, "The OS denied removing the otherwise empty stage"
        assert not list(stages[0].iterdir())


def test_saving_does_not_depend_on_temporary_directory_cleanup(tmp_path, monkeypatch):
    """Python 3.10's TemporaryDirectory cleanup ends in RecursionError when the
    stage's removal is denied, even with ignore_cleanup_errors. A newer local
    interpreter cannot show that, so stand in for it here."""
    import tempfile

    def python_3_10_cleanup(*_args, **_kwargs):
        raise RecursionError("TemporaryDirectory cleanup as on Python 3.10")

    monkeypatch.setattr(tempfile.TemporaryDirectory, "_rmtree",
                        classmethod(python_3_10_cleanup))
    path = tmp_path / "probe.py"
    assert write_script(path, "saved = True\n") == "utf-8"
    assert path.read_text(encoding="utf-8") == "saved = True\n"
    assert list(tmp_path.iterdir()) == [path]


def test_saving_preserves_executable_script_mode(tmp_path):
    import os
    import stat

    if os.name == "nt":
        pytest.skip("Windows does not expose POSIX executable mode")
    path = tmp_path / "run.py"
    path.write_text("print(1)", encoding="utf-8")
    path.chmod(0o755)
    write_script(path, "print(2)")
    assert stat.S_IMODE(path.stat().st_mode) == 0o755


@pytest.mark.parametrize("mask", [0o022, 0o027, 0o077])
def test_new_script_uses_normal_file_creation_mode_and_umask(tmp_path, mask):
    import os
    import subprocess
    import sys

    if os.name == "nt":
        pytest.skip("Windows does not expose POSIX creation permissions")
    # Change umask only in a child; it is process-wide and unsafe to change
    # around a save while application workers may also be creating files.
    code = """
import os
import stat
import sys
from pathlib import Path
from minflux_viewer.core.script_files import write_script
os.umask(int(sys.argv[2]))
path = Path(sys.argv[1])
write_script(path, 'pass')
assert stat.S_IMODE(path.stat().st_mode) == (0o666 & ~int(sys.argv[2]))
"""
    subprocess.run([sys.executable, "-c", code, str(tmp_path / "new.py"), str(mask)], check=True)
