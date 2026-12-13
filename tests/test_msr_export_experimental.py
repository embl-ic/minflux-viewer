"""The experimental, script-only ``.msr`` writer (``mfv.io.save_msr_experimental``).

The viewer's menus never save ``.msr``: an ``.msr`` is kept for original raw
acquisitions. This function is the one route left, for code only. It must show
its warning on every call -- in the Script Editor's output, in headless Python
whatever the warning filters, and in the viewer Log even from a worker -- and it
must never replace an existing file such as the original acquisition.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import threading
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from minflux_viewer.api.io import ExperimentalMsrExportWarning, save_msr_experimental
from minflux_viewer.api.msr_export import EXPERIMENTAL_MSR_WARNING
from minflux_viewer.core import loader as L

SAMPLE = Path(r"D:\Workspace\Microscopes\MINFLUX\sample data\2_3C_measurement.msr")
PACKAGE = Path(__file__).resolve().parents[1] / "minflux_viewer"
WARNING_NOTE = f"WARNING: {EXPERIMENTAL_MSR_WARNING}"


def _mfx(n=40, seed=0):
    dt = np.dtype([
        ("vld", np.bool_), ("tid", np.int32), ("tim", np.float64),
        ("itr", np.int32), ("efo", np.float64), ("cfr", np.float64),
        ("dcr", np.float64, (2,)), ("loc", np.float64, (3,)),
    ])
    rng = np.random.default_rng(seed)
    a = np.zeros(n, dt)
    a["vld"] = True
    a["tid"] = np.repeat(np.arange(n // 4), 4)[:n]
    a["tim"] = np.linspace(0, 1, n)
    a["itr"] = 3
    a["efo"] = rng.uniform(10, 100, n)
    a["cfr"] = rng.uniform(0.3, 0.9, n)
    a["dcr"] = rng.uniform(0, 1, (n, 2))
    a["loc"] = np.column_stack([
        rng.uniform(0, 1e-6, n), rng.uniform(0, 1e-6, n), rng.uniform(0, 5e-7, n)])
    return a


def _dataset(name="t.mat", seed=0, n=40):
    return L.load_from_mfx_array(_mfx(n=n, seed=seed), name=name, folder="",
                                 prefs={"data": {}})


def _names(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir())


def _hits(caught) -> list:
    return [w for w in caught if issubclass(w.category, ExperimentalMsrExportWarning)]


class _State:
    """Records what the bound namespace writes to the viewer Log."""

    def __init__(self):
        self.events: list[tuple[str, str]] = []

    def log(self, message, level="INFO", **_kwargs):
        self.events.append((level, message))


def _io(state):
    from minflux_viewer.api.io import Io

    return Io(SimpleNamespace(_state=state))


# ------------------------------------------------------------------ writing
def test_writes_a_viewer_msr_that_round_trips_with_its_processing(tmp_path):
    from minflux_viewer.msr.quick_open import is_viewer_msr, load_viewer_msr

    ds = _dataset()
    ds.set_z_scaling_factor(0.7, source="test")
    notes: list[str] = []
    with pytest.warns(ExperimentalMsrExportWarning, match="EXPERIMENTAL and RISKY"):
        out = save_msr_experimental(ds, tmp_path / "copy.msr", log=notes.append)

    assert out == (tmp_path / "copy.msr").absolute() and out.is_file()
    assert _names(tmp_path) == ["copy.msr"]                  # no staging left behind
    assert notes[0] == WARNING_NOTE                          # the warning reaches log too
    # No source .msr to copy the container from: the writer says so.
    assert any("Imspector does not" in note for note in notes), notes
    assert notes[-1] == f"[msr] experimental .msr written: {out}"
    assert is_viewer_msr(out)

    back = load_viewer_msr(out, prefs={"data": {}})
    assert len(back) == 1
    assert back[0].prop.num_loc == ds.prop.num_loc
    assert abs(back[0].cali.z_scaling_factor - 0.7) < 1e-9
    np.testing.assert_allclose(np.sort(back[0].loc_nm[:, 0]), np.sort(ds.loc_nm[:, 0]))


def test_several_datasets_become_the_channels_of_one_file(tmp_path):
    from minflux_viewer.msr.quick_open import load_viewer_msr

    first, second = _dataset("a.mat", seed=1), _dataset("b.mat", seed=2, n=24)
    with pytest.warns(ExperimentalMsrExportWarning):
        out = save_msr_experimental([first, second], tmp_path / "pair.msr")
    back = load_viewer_msr(out, prefs={"data": {}})
    assert [d.prop.num_loc for d in back] == [first.prop.num_loc, second.prop.num_loc]


def test_datasets_sharing_an_acquisition_id_are_refused(tmp_path):
    """Stacks are keyed by DID. A duplicate, crop or time channel copies its
    source's DID, and one dataset's data used to replace the other's silently."""
    first, second = _dataset("a.mat", seed=1), _dataset("b.mat", seed=2, n=24)
    for ds in (first, second):
        ds.metadata["msr_dataset_did"] = "shared-did"
    with pytest.warns(ExperimentalMsrExportWarning), \
            pytest.raises(ValueError, match="share the acquisition ID shared-did"):
        save_msr_experimental([first, second], tmp_path / "shared.msr")
    assert _names(tmp_path) == []


def test_the_internal_writer_never_replaces_a_file(tmp_path):
    from minflux_viewer.msr.writer import write_datasets_msr

    original = tmp_path / "acquisition.msr"
    original.write_bytes(b"original acquisition")
    with pytest.raises(FileExistsError):
        write_datasets_msr(original, [_dataset()])
    assert original.read_bytes() == b"original acquisition"


# ------------------------------------------------------------------ warning
def test_warns_on_every_call_even_from_the_same_line(tmp_path):
    """A plain warnings.warn is shown once per line under the default filter;
    the Script Editor reuses one namespace per tab, so a second run would be
    silent. Every call must show it."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")
        for index in range(2):
            save_msr_experimental(_dataset(), tmp_path / f"run{index}.msr")
    hits = _hits(caught)
    assert len(hits) == 2
    assert all(str(w.message) == EXPERIMENTAL_MSR_WARNING for w in hits)
    # Attributed to the calling script's line, not to the library.
    assert all(Path(w.filename).resolve() == Path(__file__).resolve() for w in hits)


@pytest.mark.parametrize("configure", [
    lambda: warnings.filterwarnings("ignore"),
    lambda: warnings.filterwarnings("ignore", category=UserWarning),
    lambda: warnings.filterwarnings("ignore", category=ExperimentalMsrExportWarning),
    lambda: warnings.simplefilter("once"),
], ids=["ignore-all", "ignore-userwarning", "ignore-category", "once"])
def test_no_warning_filter_can_hide_it(tmp_path, configure):
    """A blanket ignore is a common first notebook cell; it must not silence
    the one warning this function exists to give."""
    with warnings.catch_warnings(record=True) as caught:
        configure()
        for index in range(2):
            save_msr_experimental(_dataset(), tmp_path / f"f{index}.msr")
    assert len(_hits(caught)) == 2
    assert _names(tmp_path) == ["f0.msr", "f1.msr"]


def test_the_warning_names_the_risks():
    text = EXPERIMENTAL_MSR_WARNING
    for words in ("EXPERIMENTAL", "RISKY", "NOT an original acquisition",
                  "identity", "Imspector", "raw data", ".zarr"):
        assert words in text, words


def test_headless_python_shows_the_warning_on_every_call_even_when_ignored(tmp_path):
    """A notebook or plain script: no pytest capture, no viewer, and warnings
    ignored both on the command line and in code. Both calls from one line still
    print the warning to stderr."""
    code = (
        "import sys, warnings, numpy as np\n"
        "warnings.filterwarnings('ignore')\n"
        "from pathlib import Path\n"
        "from minflux_viewer.api.io import save_msr_experimental\n"
        "from minflux_viewer.core.dataset import build_localization_dataset\n"
        "out = Path(sys.argv[1])\n"
        "for i in range(2):\n"
        "    ds = build_localization_dataset(name='s', x_nm=np.arange(6.), y_nm=np.arange(6.))\n"
        "    save_msr_experimental(ds, out / f'nb{i}.msr')\n"
        "print('written', sorted(p.name for p in out.iterdir()))\n"
        "print('qt loaded', 'PyQt6.QtWidgets' in sys.modules)\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "PYTHONWARNINGS"}
    done = subprocess.run([sys.executable, "-W", "ignore", "-c", code, str(tmp_path)],
                          capture_output=True, text=True, encoding="utf-8", env=env,
                          timeout=300)
    assert done.returncode == 0, done.stderr
    assert done.stderr.count("ExperimentalMsrExportWarning: EXPERIMENTAL and RISKY") == 2, done.stderr
    assert "written ['nb0.msr', 'nb1.msr']" in done.stdout
    assert "qt loaded False" in done.stdout


# ------------------------------------------------------------------ refusals
def test_never_replaces_an_existing_file(tmp_path):
    original = tmp_path / "acquisition.msr"
    original.write_bytes(b"original acquisition")
    with pytest.warns(ExperimentalMsrExportWarning), pytest.raises(FileExistsError):
        save_msr_experimental(_dataset(), original)
    assert original.read_bytes() == b"original acquisition"
    assert _names(tmp_path) == ["acquisition.msr"]


def test_a_file_created_at_the_last_moment_is_not_replaced(tmp_path, monkeypatch):
    """Another program creates the destination after every check, immediately
    before publication: publication itself refuses it, in one file-system step."""
    from minflux_viewer.core import file_transactions as ft

    target = tmp_path / "late.msr"
    real = ft.publish_new

    def another_program_first(stage, destination):
        subprocess.run([sys.executable, "-c",
                        "import sys; open(sys.argv[1], 'xb').write(b'another program')",
                        str(destination)], check=True, timeout=60)
        real(stage, destination)
    monkeypatch.setattr(ft, "publish_new", another_program_first)
    with pytest.warns(ExperimentalMsrExportWarning), pytest.raises(FileExistsError):
        save_msr_experimental(_dataset(), target)
    assert target.read_bytes() == b"another program"
    assert _names(tmp_path) == ["late.msr"]


def test_the_source_acquisition_itself_is_refused(tmp_path):
    """The container-copy route reads the source; writing back onto it must be
    refused, not attempted."""
    source = tmp_path / "source.msr"
    source.write_bytes(b"vendor bytes")
    ds = _dataset()
    ds.metadata["msr_source_path"] = str(source)
    with pytest.warns(ExperimentalMsrExportWarning), pytest.raises(FileExistsError):
        save_msr_experimental(ds, source)
    assert source.read_bytes() == b"vendor bytes"


@pytest.mark.parametrize(("make", "name", "error"), [
    (lambda ds: ds, "copy.npy", ValueError),
    (lambda ds: ds, "copy", ValueError),
    (lambda ds: "not a dataset", "copy.msr", TypeError),
    (lambda ds: [], "copy.msr", ValueError),
    (lambda ds: [ds, ds], "copy.msr", ValueError),
    (lambda ds: [ds, object()], "copy.msr", TypeError),
])
def test_invalid_requests_warn_and_write_nothing(tmp_path, make, name, error):
    with pytest.warns(ExperimentalMsrExportWarning), pytest.raises(error):
        save_msr_experimental(make(_dataset()), tmp_path / name)
    assert _names(tmp_path) == []


# ------------------------------------------------------- the bound namespace
def test_the_viewer_namespace_also_logs_the_warning_on_the_gui_thread(tmp_path):
    state = _State()
    io = _io(state)
    assert io.ExperimentalMsrExportWarning is ExperimentalMsrExportWarning
    with pytest.warns(ExperimentalMsrExportWarning):
        out = io.save_msr_experimental(_dataset(), tmp_path / "logged.msr")
    assert out.is_file()
    assert state.events[0] == ("WARN", EXPERIMENTAL_MSR_WARNING)
    infos = [message for level, message in state.events if level == "INFO"]
    assert infos and infos[-1] == f"[msr] experimental .msr written: {out}"
    assert WARNING_NOTE not in infos                 # logged once, at WARN


def test_the_viewer_namespace_logs_the_warning_even_with_its_own_log(tmp_path):
    state, notes = _State(), []
    io = _io(state)
    with pytest.warns(ExperimentalMsrExportWarning):
        io.save_msr_experimental(_dataset(), tmp_path / "own.msr", log=notes.append)
    assert state.events == [("WARN", EXPERIMENTAL_MSR_WARNING)]
    assert notes[0] == WARNING_NOTE
    assert notes[-1].startswith("[msr] experimental .msr written")


def test_a_worker_thread_shows_the_warning_and_passes_it_to_log(tmp_path):
    state, notes = _State(), []
    io = _io(state)
    ds = _dataset()
    result: list = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")
        worker = threading.Thread(target=lambda: result.append(
            io.save_msr_experimental(ds, tmp_path / "worker.msr", log=notes.append)))
        worker.start()
        worker.join(timeout=60)
    assert not worker.is_alive()
    assert result and result[0].is_file()
    assert len(_hits(caught)) == 1
    assert notes[0] == WARNING_NOTE
    # Never logged directly from the worker: the entry is relayed, and only the
    # GUI event loop delivers it (next test).
    assert ("WARN", EXPERIMENTAL_MSR_WARNING) not in state.events


def test_a_worker_thread_reaches_the_viewer_log_through_the_gui_thread(qtbot, tmp_path):
    state = _State()
    io = _io(state)                                  # built on the GUI thread
    ds = _dataset()
    caller: list = []

    def work():
        caller.append(threading.current_thread() is threading.main_thread())
        io.save_msr_experimental(ds, tmp_path / "relayed.msr")

    with warnings.catch_warnings(record=True):
        worker = threading.Thread(target=work)
        worker.start()
        worker.join(timeout=60)
    assert caller == [False]
    qtbot.waitUntil(lambda: ("WARN", EXPERIMENTAL_MSR_WARNING) in state.events, timeout=5000)
    qtbot.waitUntil(lambda: any(level == "INFO" and "experimental .msr written" in message
                                for level, message in state.events), timeout=5000)


# --------------------------------------------------- reachable from code only
def test_no_save_route_reaches_the_writer(tmp_path):
    from minflux_viewer.api import io as api_io
    from minflux_viewer.api._recording import RECORDABLE
    from minflux_viewer.core import formats
    from minflux_viewer.core.dataset_io import IO_FORMATS, save_dataset

    assert "msr" not in {spec.key for spec in formats.save_formats()}
    assert "msr" not in {spec.key for spec in formats.offered_save_formats()}
    with pytest.raises(ValueError):
        formats.writer_for("msr")
    assert "msr" not in IO_FORMATS
    with pytest.raises(ValueError):
        save_dataset(_dataset(), tmp_path / "x.msr", fmt="msr")
    assert _names(tmp_path) == []
    assert not any("msr" in key for key in RECORDABLE)
    assert {"save_msr_experimental", "ExperimentalMsrExportWarning"} <= set(api_io.__all__)


def _python_modules():
    for path in PACKAGE.rglob("*.py"):
        rel = path.relative_to(PACKAGE).as_posix()
        package = ".".join(["minflux_viewer", *path.relative_to(PACKAGE).parent.parts])
        yield rel, package, ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _imported(node, package):
    """Absolute module names an import node brings in (and ``module.name``)."""
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if isinstance(node, ast.ImportFrom):
        base = node.module or ""
        if node.level:
            parts = package.split(".")
            parts = parts[:len(parts) - node.level + 1]
            base = ".".join([*parts, base]) if base else ".".join(parts)
        return [base] + [f"{base}.{alias.name}" for alias in node.names]
    return []


def test_only_the_scripting_function_imports_the_writer():
    """Statically: no other module of the application imports the MSR writer
    or its container copier, or names the writer in a registry string."""
    allowed = {"api/msr_export.py", "msr/writer.py"}
    guarded = {"minflux_viewer.msr.writer", "minflux_viewer.msr.transplant"}
    offenders = []
    for rel, package, tree in _python_modules():
        if rel in allowed:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if "msr.writer:" in node.value or "msr.transplant:" in node.value:
                    offenders.append(f"{rel}: registry string {node.value!r}")
            offenders += [f"{rel}: imports {name}" for name in _imported(node, package)
                          if name in guarded]
    assert offenders == []


def test_no_application_code_outside_the_api_calls_the_scripting_function():
    """A menu entry, context menu, dialog button or Reader route would have to
    call it; only the api package may (help/completion strings are text)."""
    offenders = []
    for rel, package, tree in _python_modules():
        if rel.startswith("api/"):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id == "save_msr_experimental":
                offenders.append(f"{rel}:{node.lineno}: name")
            elif isinstance(node, ast.Attribute) and node.attr == "save_msr_experimental":
                offenders.append(f"{rel}:{node.lineno}: attribute")
            offenders += [f"{rel}:{node.lineno}: imports {name}"
                          for name in _imported(node, package)
                          if name == "minflux_viewer.api.msr_export"
                          or name.endswith(".save_msr_experimental")]
    assert offenders == []


# ------------------------------------------------------------------ real data
@pytest.mark.skipif(not SAMPLE.is_file(), reason="reference .msr not present")
def test_a_real_acquisition_is_copied_and_left_untouched(tmp_path):
    """Datasets read from a real .msr reuse its container while the source
    file itself is only read."""
    from minflux_viewer.api.io import msr
    from minflux_viewer.msr.quick_open import is_viewer_msr, load_viewer_msr

    before = SAMPLE.stat()
    with msr.read(str(SAMPLE)) as acquisition:
        datasets = [acquisition.dataset(i) for i in range(len(acquisition.entries))]
    notes: list[str] = []
    with pytest.warns(ExperimentalMsrExportWarning):
        out = save_msr_experimental(datasets, tmp_path / "copy.msr", log=notes.append)
    after = SAMPLE.stat()
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)
    assert any("the source's own container" in note for note in notes), notes
    assert is_viewer_msr(out) and not is_viewer_msr(SAMPLE)
    back = load_viewer_msr(out, prefs={"data": {}})
    assert [d.prop.num_loc for d in back] == [d.prop.num_loc for d in datasets]


# ------------------------------------------------------------- Script Editor
@pytest.fixture
def editor(qtbot):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from minflux_viewer import scripting
    from minflux_viewer.core.app_state import AppState
    from minflux_viewer.ui.tools.script_editor_window import ScriptEditorWindow

    state = AppState()
    state.save_prefs = lambda: None
    state.mfv = scripting.create_facade(state)
    window = ScriptEditorWindow(state)
    qtbot.addWidget(window)
    yield window
    window.force_close()


def _stderr_showwarning(message, category, filename, lineno, file=None, line=None):
    """Python's own display: format and write to the *current* sys.stderr.

    pytest records warnings per test instead of printing them, so this restores
    what the running application does -- where the Script Editor has replaced
    sys.stderr with its output pane for the duration of the script.
    """
    sys.stderr.write(warnings.formatwarning(message, category, filename, lineno, line))


def _log_warnings(state) -> list[dict]:
    return [event for event in state.log_history
            if event["level"] == "WARN" and event["message"] == EXPERIMENTAL_MSR_WARNING]


def test_the_script_editor_shows_the_warning_on_every_run(editor, tmp_path):
    editor._tab.namespace["ds"] = _dataset()
    for index in range(2):
        target = tmp_path / f"script{index}.msr"
        editor._clear_output()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")             # cannot hide it either
            warnings.showwarning = _stderr_showwarning
            editor._execute(f"path = mfv.io.save_msr_experimental(ds, {str(target)!r})")
        out = editor.output.toPlainText()
        assert "ExperimentalMsrExportWarning" in out, out
        assert "EXPERIMENTAL and RISKY" in out
        assert ">>> Done" in out
        assert target.is_file()
    assert len(_log_warnings(editor._state)) == 2


def test_a_background_task_from_the_script_editor_logs_the_warning(editor, tmp_path, qtbot):
    """The documented pattern: the write runs in mfv.run.background, here after
    the script has returned (the next test warns while it still runs)."""
    target = tmp_path / "worker.msr"
    gate = threading.Event()
    editor._tab.namespace.update(ds=_dataset(), gate=gate)
    with warnings.catch_warnings(record=True):
        editor._execute(
            "mfv.run.background(lambda task: (gate.wait(30), mfv.io.save_msr_experimental("
            f"ds, {str(target)!r}, log=task.log))[1], name='experimental msr copy')")
        gate.set()
        qtbot.waitUntil(lambda: target.is_file() and len(_log_warnings(editor._state)) == 1,
                        timeout=30000)
        # log=task.log carries the same text through the task's own channel.
        qtbot.waitUntil(lambda: any(event["message"] == WARNING_NOTE
                                    for event in editor._state.log_history), timeout=5000)
    assert ">>> Done" in editor.output.toPlainText()


def test_a_worker_warning_while_the_script_runs_is_shown_by_the_gui_thread(
        editor, tmp_path, qtbot, monkeypatch):
    """The worker warns while the script still owns sys.stderr: the warning is
    queued to the GUI thread, never written into the pane by the worker."""
    target = tmp_path / "while-running.msr"
    writers: list[int] = []
    real = editor._output_to

    def spy(tab, text, *, is_err=False):
        writers.append(threading.get_ident())
        real(tab, text, is_err=is_err)
    monkeypatch.setattr(editor, "_output_to", spy)
    editor._tab.namespace["ds"] = _dataset()
    with warnings.catch_warnings():
        warnings.showwarning = _stderr_showwarning
        editor._execute(
            "import threading\n"
            "worker = threading.Thread(target=lambda: mfv.io.save_msr_experimental("
            f"ds, {str(target)!r}))\n"
            "worker.start()\n"
            "worker.join(60)\n")
        qtbot.waitUntil(lambda: "EXPERIMENTAL and RISKY" in editor.output.toPlainText(),
                        timeout=10000)
    assert target.is_file()
    assert set(writers) == {threading.get_ident()}
    qtbot.waitUntil(lambda: len(_log_warnings(editor._state)) == 1, timeout=5000)
