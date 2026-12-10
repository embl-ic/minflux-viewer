"""File open controller delegated by MainWindow."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from PyQt6.QtWidgets import QDialog, QFileDialog, QMessageBox

from minflux_viewer.core import formats as _formats
from minflux_viewer.core.open_resolution import by_extension
from minflux_viewer.core.open_resolution import report as _report_open
from minflux_viewer.ui.common.background_tasks import BackgroundTask
from minflux_viewer.ui.common.msr_install import install_direct_acquisition as _install_direct_msr
from minflux_viewer.ui.common.qt_lifecycle import gui_action
from minflux_viewer.ui.controllers.window_support import (
    _FMT_LOADERS,
    _SCRIPT_EXTS,
    _SUPPORTED_EXTS,
    _ZarrIoTask,
)

if TYPE_CHECKING:
    from minflux_viewer.ui.main_window import MainWindow


def _open_dialog(self: MainWindow) -> None:
    default = self._state.prefs["file"].get("default_folder", str(Path.home()))
    # Open… is for recognized MINFLUX data formats. Spreadsheets and TIFFs
    # have their own File-menu entries; drag-drop still accepts everything.
    paths, _ = QFileDialog.getOpenFileNames(
        self,
        "Open MINFLUX data",
        default,
        "MINFLUX data (*.mat *.npy *.msr *.json *.zarr);;"
            "MATLAB (*.mat);;"
            "NumPy (*.npy);;"
            "Imspector .msr (*.msr);;"
            "MINFLUX JSON (*.json);;"
            "Zarr (*.zarr);;"
            "All files (*)",
    )
    for p in paths:
        self._route_file(p)


def _open_msr_dialog(self: MainWindow, msr_path: str) -> None:
    """Parse once, then use the vendor-file opening preference.

        Saved application files always restore their recorded state directly.
        Vendor Direct opens complete datasets at recorded coordinates, one
        overlay per file, or the image viewer for an image-only file. Reader
        opens the parsed acquisition workspace without registering datasets.

        **The file is read once.** It is parsed in the background *before* the
        route is chosen, because both routes need that parse; the reader then
        opens with the result instead of reading the file again. Choosing by a
        separate scan of every byte first used to double the reading, the
        slowest part of opening a file on a network share."""
    if not msr_path:
        return
    from minflux_viewer.msr.msr_parser import parse_general
    from minflux_viewer.msr.quick_open import datasets_from_parsed, parsed_has_viewer_state
    from minflux_viewer.ui.dialogs.msr_import_dialog import open_msr

    name = Path(msr_path).name
    import copy
    prefs = copy.deepcopy(self._state.prefs)
    direct = prefs.get("file", {}).get("msr_open_mode", "reader") == "direct"
    # Set by the worker before the restore starts, read on the GUI thread once
    # the task has ended: a failure after it is a failed restore of our own
    # file, one before it a file the reader should show the error for.
    restoring = {"ours": False, "parsed": False}

    def work(report):
        report(f"Reading {name}")
        # The worker must not touch Qt, so its Log lines are collected here
        # and written on the GUI thread; list.append is all this is.
        messages: list[str] = []
        parsed = parse_general(msr_path, str(Path(msr_path).parent), log=messages.append)
        restoring["parsed"] = True
        ours = parsed_has_viewer_state(parsed)
        if not ours and not direct:
            return parsed, None, messages
        restoring["ours"] = ours
        report(f"{'Restoring' if ours else 'Opening'} {name}")
        return parsed, datasets_from_parsed(parsed, msr_path, prefs=prefs,
                                          log=messages.append), messages

    def done(result) -> None:
        if self._is_shutting_down:
            return
        parsed, datasets, messages = result
        if datasets is None:
            _report_open("OPENED", name, "in the MSR reader")
            open_msr(msr_path, self._state, parent=self, parsed=parsed, parse_log=messages)
            return
        if restoring["ours"]:
            self._state.log(f"Opening '{name}': MINFLUX Viewer .msr, "
                            "restoring its saved processing state.")
            self._on_viewer_msr_loaded(datasets, name, msr_path, messages=messages)
        else:
            _install_direct_msr(self, datasets, parsed, msr_path, messages)

    decision = _current_decision(self, msr_path)

    def failed(message: str) -> None:
        if self._is_shutting_down:
            return
        if restoring["ours"]:
            self._on_msr_open_failed(name, message)
        elif restoring["parsed"]:
            _load_failed_after_open(self, name, message)
        else:
            # Not readable as OBF: the content may be another known kind
            # (rule 3); otherwise the reader shows the parse error.
            _on_open_failed(self, decision, message, report=lambda text: open_msr(
                msr_path, self._state, parent=self, parse_error=text))

    task = BackgroundTask(work, description=f"Reading {name}", category="load")
    task.signals.stage.connect(lambda text: self._state.status_progress(text))
    task.signals.done.connect(done)
    task.signals.failed.connect(failed)
    self._begin_file_io(task)


def _open_viewer_msr(self: MainWindow, msr_path: str) -> None:
    """Open a ``.msr`` this application wrote, restoring its session."""
    from minflux_viewer.msr.quick_open import load_viewer_msr
    name = Path(msr_path).name
    self._state.log(f"Opening '{name}': MINFLUX Viewer .msr, "
                        "restoring its saved processing state.")
    prefs = self._state.prefs
    def work(report):
        report(f"Reading {name}")
        # The worker must not touch Qt, so what the restore did is collected
        # here and logged on the GUI thread; list.append is all this is.
        messages: list[str] = []
        datasets = load_viewer_msr(msr_path, prefs=prefs, log=messages.append)
        report(f"Read {name}")
        return datasets, messages
    task = BackgroundTask(work, description=f"Opening {name}", category="load")
    task.signals.stage.connect(lambda text: self._state.status_progress(text))
    task.signals.done.connect(
        lambda result, _n=name, _p=msr_path: self._on_viewer_msr_loaded(
            result[0], _n, _p, messages=result[1]))
    task.signals.failed.connect(
        lambda message, _n=name: self._on_msr_open_failed(_n, message))
    self._begin_file_io(task)


def _on_viewer_msr_loaded(self: MainWindow, datasets, name: str, path: str,
                          *, messages=None) -> None:
    if self._is_shutting_down:
        return
    for message in messages or ():
        self._state.log(message)
    if not datasets:
        _report_open("OPENED", name, "MINFLUX Viewer .msr, no MINFLUX datasets in it")
        self._state.log(f"'{name}' holds no MINFLUX datasets.", "WARN")
        return
    # An overlay saved to .msr keeps every channel in the one file, so the
    # group is rebuilt here rather than left as unrelated datasets. The ids
    # are re-minted per open: the saved one identified the group inside the
    # file, not across sessions.
    try:
        from minflux_viewer.ui.common.msr_install import install_datasets
        imported, existing = install_datasets(self._state, self, datasets, path, restore=True)
    except Exception as exc:  # noqa: BLE001 - Qt callback boundary
        # As for any other dataset whose add fails: its record and one error.
        self._on_msr_open_failed(name, str(exc))
        return
    _report_open("OPENED", name, f"MINFLUX Viewer .msr, {len(imported)} dataset(s), {len(existing)} already open")
    # Open Recent is recorded by add_dataset from dataset.file.recent_path,
    # which load_viewer_msr sets to the source .msr -- there is deliberately
    # no second call here.
    self._status_label.setText(
        f"Opened {name}: {len(imported)} dataset(s), {len(existing)} already open; saved state restored for new datasets.")


def _on_msr_open_failed(self: MainWindow, name: str, message: str) -> None:
    """A MINFLUX Viewer ``.msr`` that could not be restored. Its content is
        known (OBF, ours), so there is nothing to rescue it as."""
    first_line = (str(message).strip().splitlines() or [""])[0][:300]
    _report_open("FAILED", name, f"restoring MINFLUX Viewer .msr: {first_line}")
    self._state.log(f"Failed to open '{name}': {message}", "ERROR")
    if not self._is_shutting_down:
        QMessageBox.critical(self, "Open failed",
                             f"Could not open {name}:\n{message}")


def sample_presets(self: MainWindow) -> list:
    from minflux_viewer.core.sample_presets import load_presets
    return load_presets(self._state.prefs)


def set_sample_presets(self: MainWindow, presets: list) -> None:
    """Persist the Sample-Data presets and rebuild the File submenu."""
    from minflux_viewer.core.sample_presets import save_presets
    save_presets(self._state.prefs, presets)
    self._state.save_prefs()
    self._rebuild_sample_menu()


def _rebuild_sample_menu(self: MainWindow) -> None:
    """(Re)build File › Open Sample Data from the persisted presets."""
    menu = getattr(self, "menuOpenSample", None)
    if menu is None:
        return
    menu.clear()
    for preset in self.sample_presets():
        act = menu.addAction(preset["name"])
        act.triggered.connect(lambda _=False, p=dict(preset): self.generate_simulated(p))
    menu.addSeparator()
    edit = menu.addAction("Edit presets (Data Simulator)…")
    edit.triggered.connect(self._open_data_simulator)


def _open_data_simulator(self: MainWindow) -> None:
    from minflux_viewer.ui.common.modeless import show_modeless
    from minflux_viewer.ui.tools.data_simulator_window import DataSimulatorWindow
    show_modeless(DataSimulatorWindow(self._state, owner=self), self)


def _finalize_sim_dataset(self, name, coords, tid, attrs):
    """Build one simulated dataset from arrays (version = 'simulation', Z scaling factor pinned)."""
    import uuid

    from minflux_viewer.core.dataset import build_localization_dataset
    attrs = dict(attrs or {})
    tim = attrs.pop("tim", None)
    ds = build_localization_dataset(
        name=name, x_nm=coords[:, 0], y_nm=coords[:, 1], z_nm=coords[:, 2],
        tid=tid, tim=tim, attrs=attrs, source_version="simulation",
        prefs=self._state.prefs)
    ds.file.folder = f"<simulated>/{uuid.uuid4().hex}"
    ds.metadata["simulated"] = True
    # Coordinates are the true simulated nm — pin Z scaling factor to 1.0 and suppress the
    # post-load auto-anisotropy estimate.
    try:
        ds.set_z_scaling_factor(1.0, source="simulated (true z)")
        ds.derived["z_scaling_factor"] = 1.0
    except Exception:
        pass
    # Attach the acquisition's shared fiducial beads (one set per Generate
    # call, so every channel of an overlay carries the same beads) — written
    # to grd/mbm/points when saved to .msr.
    spec = getattr(self, "_sim_bead_spec", None)
    if spec is not None:
        pts, pbg, used = spec
        ds.metadata["mbm_points"] = pts
        ds.metadata["mbm_points_by_gri"] = pbg
        ds.metadata["mbm_used"] = used
    return ds, int(coords.shape[0]), (int(tid.max()) if tid.size else 0)


def _build_simulated_dataset(self: MainWindow, name: str, kwargs: dict):
    from minflux_viewer.core.simulate import simulate_localizations
    coords, tid, attrs = simulate_localizations(**kwargs)
    return self._finalize_sim_dataset(name, coords, tid, attrs)


def generate_simulated(self: MainWindow, config: dict, *, include_beads: bool = False,
                       bead_count: int = 4) -> None:
    """Generate the dataset(s) for a Data-Simulator config / Sample-Data preset.
        ``channels > 1`` builds a multi-channel overlay; the NPC overlay / DCR
        multi-sims build a co-registered overlay / a single DCR-mixed dataset.

        When ``include_beads`` is set, one shared set of synthetic fiducial beads
        is generated for this call and attached to every produced dataset (so
        saving to .msr writes ``grd/mbm/points``)."""
    from minflux_viewer.core.sample_presets import normalize_preset
    from minflux_viewer.core.simulate import sim_kind
    p = normalize_preset(config)
    self._sim_bead_spec = None
    if include_beads:
        try:
            from minflux_viewer.core.simulate import simulate_beads
            field = float((p.get("params") or {}).get("size_nm", 5000.0))
            self._sim_bead_spec = simulate_beads(
                bead_count, field_nm=field, dim=int(p["dim"]), seed=p["seed"])
        except Exception as exc:
            self._state.log(f"Bead simulation failed: {exc}", "WARNING")
            self._sim_bead_spec = None
    try:
        kind = sim_kind(p["structure"])
        if kind == "overlay":
            self._generate_sim_overlay(p)
        elif kind == "dcr":
            self._generate_sim_dcr(p)
        elif kind == "ecoli":
            self._generate_sim_ecoli(p)
        elif kind == "tracking":
            self._generate_sim_tracking(p)
        elif kind == "track_overlay":
            self._generate_sim_track_overlay(p)
        else:
            self._generate_sim_single(p)
    finally:
        self._sim_bead_spec = None


def _generate_sim_overlay(self: MainWindow, p: dict) -> None:
    """NPC 3-channel overlay: co-registered channels on one shared scaffold."""
    import uuid

    from minflux_viewer.core.overlay import overlay_color_cycle
    from minflux_viewer.core.simulate import simulate_npc_overlay
    label = p["name"]
    self._status_label.setText(f"Simulating {label}…")
    try:
        chans = simulate_npc_overlay(
            p["params"], locs_per_trace=p["locs_per_trace"],
            precision_nm=p["precision_nm"], seed=p["seed"])
        overlay_id = f"sim:{uuid.uuid4().hex}"
        overlay_index = int(getattr(self, "_next_overlay_index", 1))
        self._next_overlay_index = overlay_index + 1
        cycle = overlay_color_cycle(self._state.prefs)
        prev_suspend = getattr(self._state, "suspend_auto_render", False)
        self._state.suspend_auto_render = True
        made: list[int] = []
        try:
            for order, ch in enumerate(chans, start=1):
                ds, _n, _t = self._finalize_sim_dataset(
                    f"Sample: {label} · {ch['name']}", ch["coords"], ch["tid"], ch["attrs"])
                lut = ch.get("lut") or cycle[(order - 1) % len(cycle)]
                ds.state.update({
                    "overlay_id": overlay_id, "render_group_id": overlay_id,
                    "overlay_index": overlay_index, "overlay_order": order,
                    "overlay_lut": lut, "render_channel_lut": lut})
                ds.metadata["overlay_id"] = overlay_id
                made.append(self._state.add_dataset(ds))
        finally:
            self._state.suspend_auto_render = prev_suspend
        self._state.log(
            f"Generated sample data '{label}': {len(chans)} co-registered "
                f"channel(s) on a shared NPC scaffold ({', '.join(c['name'] for c in chans)}).")
        if made:
            self._show_render(made[0])
    except Exception as exc:
        self._state.log(f"Sample data generation failed: {exc}", "ERROR")
        QMessageBox.critical(self, "Data Simulator", str(exc))
        self._status_label.setText("Sample data failed.")


def _generate_sim_dcr(self: MainWindow, p: dict) -> None:
    """NPC 2-channel by DCR: one dataset, two reporters via a bimodal ``dcr``."""
    from minflux_viewer.core.simulate import simulate_npc_dcr
    label = p["name"]
    self._status_label.setText(f"Simulating {label}…")
    try:
        coords, tid, attrs = simulate_npc_dcr(
            p["params"], locs_per_trace=p["locs_per_trace"],
            precision_nm=p["precision_nm"], seed=p["seed"])
        ds, nloc, ntr = self._finalize_sim_dataset(f"Sample: {label}", coords, tid, attrs)
        self._state.log(
            f"Generated sample data '{label}': {nloc:,} localization(s), {ntr:,} trace(s); "
                "two reporters mixed with a bimodal 'dcr' (separate via Process › Channel › "
                "Separate Channel by DCR).")
        self._state.add_dataset(ds)
    except Exception as exc:
        self._state.log(f"Sample data generation failed: {exc}", "ERROR")
        QMessageBox.critical(self, "Data Simulator", str(exc))
        self._status_label.setText("Sample data failed.")


def _generate_sim_tracking(self: MainWindow, p: dict) -> None:
    """A pure tracking dataset: molecules moving, with real timestamps."""
    from minflux_viewer.core.simulate import simulate_tracking_shells
    label = p["name"]
    self._status_label.setText(f"Simulating {label}\u2026")
    try:
        coords, tid, attrs = simulate_tracking_shells(
            p["params"], precision_nm=p["precision_nm"], seed=p["seed"])
        ds, nloc, ntr = self._finalize_sim_dataset(
            f"Sample: {label}", coords, tid, attrs)
        span = float(attrs["tim"].max() - attrs["tim"].min())
        self._state.log(
            f"Generated sample data '{label}': {nloc:,} localization(s), "
                f"{ntr:,} track(s) over {span:,.0f} s. Open View \u203a Tracking "
                "View to play them.")
        self._state.add_dataset(ds)
    except Exception as exc:
        self._state.log(f"Sample data generation failed: {exc}", "ERROR")
        QMessageBox.critical(self, "Data Simulator", str(exc))
        self._status_label.setText("Sample data failed.")


def _generate_sim_track_overlay(self: MainWindow, p: dict) -> None:
    """A structure channel and a tracking channel, as one overlay.

        The two-colour trafficking design: the scaffold is the reference frame
        and the cargo moves through it, so the two must arrive grouped or the
        Tracking View has nothing to draw its comets over.
        """
    import uuid

    from minflux_viewer.core.simulate import simulate_npc_tracking
    label = p["name"]
    self._status_label.setText(f"Simulating {label}\u2026")
    try:
        chans = simulate_npc_tracking(
            p["params"], locs_per_trace=p["locs_per_trace"],
            precision_nm=p["precision_nm"], seed=p["seed"])
        overlay_id = f"sim:{uuid.uuid4().hex}"
        overlay_index = int(getattr(self, "_next_overlay_index", 1))
        self._next_overlay_index = overlay_index + 1
        prev_suspend = getattr(self._state, "suspend_auto_render", False)
        self._state.suspend_auto_render = True
        made: list[int] = []
        try:
            for order, ch in enumerate(chans, start=1):
                ds, _n, _t = self._finalize_sim_dataset(
                    f"Sample: {label} \u00b7 {ch['name']}",
                    ch["coords"], ch["tid"], ch["attrs"])
                lut = ch.get("lut") or "Gray"
                ds.state.update({
                    "overlay_id": overlay_id, "render_group_id": overlay_id,
                    "overlay_index": overlay_index, "overlay_order": order,
                    "overlay_lut": lut, "render_channel_lut": lut})
                ds.metadata["overlay_id"] = overlay_id
                # Recorded so the Tracking View's role guess can be checked
                # against what was simulated, rather than only inferred.
                ds.metadata["simulated_role"] = ch.get("role", "")
                made.append(self._state.add_dataset(ds))
        finally:
            self._state.suspend_auto_render = prev_suspend
        counts = " + ".join(f"{c['coords'].shape[0]:,}" for c in chans)
        self._state.log(
            f"Generated sample data '{label}': {len(chans)} channel(s) "
                f"({counts} localizations) as one overlay \u2014 a static scaffold "
                "and cargo tracked through it. Open View \u203a Tracking View.")
        if made:
            self._state.set_active(made[0])
    except Exception as exc:
        self._state.log(f"Sample data generation failed: {exc}", "ERROR")
        QMessageBox.critical(self, "Data Simulator", str(exc))
        self._status_label.setText("Sample data failed.")


def _generate_sim_ecoli(self: MainWindow, p: dict) -> None:
    """One rod cell of labelled HlyB dimers — a known-distance control."""
    from minflux_viewer.core.simulate import simulate_ecoli_hlyb
    label = p["name"]
    self._status_label.setText(f"Simulating {label}…")
    try:
        params = p["params"]
        coords, tid, attrs = simulate_ecoli_hlyb(
            params, locs_per_trace=p["locs_per_trace"],
            precision_nm=p["precision_nm"], seed=p["seed"])
        ds, nloc, ntr = self._finalize_sim_dataset(
            f"Sample: {label}", coords, tid, attrs)
        self._state.log(
            f"Generated sample data '{label}': {nloc:,} localization(s), "
                f"{ntr:,} trace(s); HlyB dimers planted at "
                f"{float(params['dimer_distance_nm']):g} +/- "
                f"{float(params['dimer_distance_sd_nm']):g} nm on a "
                f"{float(params['cell_length_nm']):g} x "
                f"{2 * float(params['cell_radius_nm']):g} nm rod "
                f"({float(params['dimer_fraction']) * 100:.0f}% of subunits "
                f"paired, {float(params['detection_probability']) * 100:.0f}% "
                f"detected). Every trace is one subunit seen once, so there are "
                f"no repeat visits and no drift — run Plugins > HlyB/D subunit "
                f"pair analysis on it to check the workflow recovers the "
                f"planted distance.")
        self._state.add_dataset(ds)
    except Exception as exc:
        self._state.log(f"Sample data generation failed: {exc}", "ERROR")
        QMessageBox.critical(self, "Data Simulator", str(exc))
        self._status_label.setText("Sample data failed.")


def _generate_sim_single(self: MainWindow, p: dict) -> None:
    """Generate a single-structure sample (``channels > 1`` = independent overlay)."""
    import uuid

    from minflux_viewer.core.overlay import overlay_color_cycle
    from minflux_viewer.core.sample_presets import simulate_kwargs
    label = p["name"]
    channels = p["channels"]
    kwargs = simulate_kwargs(p)
    self._status_label.setText(f"Simulating {label}…")
    try:
        if channels <= 1:
            ds, nloc, ntr = self._build_simulated_dataset(f"Sample: {label}", kwargs)
            self._state.log(
                f"Generated sample data '{label}': {nloc:,} localization(s), "
                    f"{ntr:,} trace(s) ({p['dim']}-D, precision {p['precision_nm']:g} nm).")
            self._state.add_dataset(ds)
            return
        # multi-channel overlay: build each channel, link, open one grouped view
        overlay_id = f"sim:{uuid.uuid4().hex}"
        overlay_index = int(getattr(self, "_next_overlay_index", 1))
        self._next_overlay_index = overlay_index + 1
        cycle = overlay_color_cycle(self._state.prefs)
        prev_suspend = getattr(self._state, "suspend_auto_render", False)
        self._state.suspend_auto_render = True
        made: list[int] = []
        try:
            for ch in range(channels):
                kw = dict(kwargs)
                if kw.get("seed") is not None:
                    kw["seed"] = int(kw["seed"]) + ch      # distinct realizations
                ds, nloc, _ntr = self._build_simulated_dataset(
                    f"Sample: {label} (ch{ch + 1})", kw)
                lut = cycle[ch % len(cycle)]
                ds.state.update({
                    "overlay_id": overlay_id, "render_group_id": overlay_id,
                    "overlay_index": overlay_index, "overlay_order": ch + 1,
                    "overlay_lut": lut, "render_channel_lut": lut})
                ds.metadata["overlay_id"] = overlay_id
                made.append(self._state.add_dataset(ds))
        finally:
            self._state.suspend_auto_render = prev_suspend
        self._state.log(
            f"Generated sample data '{label}': {channels} channel(s) overlaid.")
        if made:
            self._show_render(made[0])
    except Exception as exc:
        self._state.log(f"Sample data generation failed: {exc}", "ERROR")
        QMessageBox.critical(self, "Data Simulator", str(exc))
        self._status_label.setText("Sample data failed.")


@gui_action("Open file")
def _route_file(self: MainWindow, path: str) -> None:
    """
        Route one file the user named: its extension first, its content second
        (``core.open_resolution``). Unsupported types are reported to the Log.
        """
    # Opening a file is not always "load a dataset": the registry says what
    # this one should DO. A .msr opens the MSR reader, a ROI set goes to the
    # ROI Manager, a filter preset to the Filter dialog. The .json fork is
    # decided by positive content markers, in a declared order -- the old
    # code tried to load data first and only looked for a filter preset if
    # that raised, so a malformed data file was indistinguishable from one.
    # A signature that contradicts the extension, or a missing extension, is
    # resolved by content -- and said so in the Log and the Console.
    from minflux_viewer.core.open_resolution import plan_open

    decision = plan_open(path)
    if decision.spec is _formats.UNDETERMINED:
        # A file opened by its content keeps that decision while its JSON
        # kind is found: the WARN is given once the kind is known, and a
        # failure then is final.
        _classify_json_in_background(
            self, path, origin=decision if decision.content_based else None)
        return
    _act_on_decision(self, decision)


def _act_on_decision(self: MainWindow, decision) -> None:
    """Open, or report, what ``plan_open`` or a rescue decided."""
    from minflux_viewer.core.open_resolution import Outcome, supported_extensions_text

    name = decision.path.name
    if decision.spec is None:
        if decision.outcome is Outcome.NOT_SUPPORTED:
            self._state.log(f"'{name}' was not opened: {decision.reason}.", "WARN")
        else:
            self._state.log(
                f"Unsupported file type: '{name}' ({decision.reason}). "
                f"Supported: {supported_extensions_text()}.", "WARN")
        self._status_label.setText(f"Skipped: {name} (unsupported type)")
        return
    if decision.content_based:
        self._state.log(
            f"'{name}': {decision.reason} — opening it as {decision.spec.label}.", "WARN")
    _dispatch_decision(self, decision)


def _dispatch_decision(self: MainWindow, decision) -> None:
    """``_dispatch_open`` carrying *decision*, so a failure knows whether the
    file was already opened by its content (then it is final)."""
    self._next_open_decision = decision
    try:
        _dispatch_open(self, str(decision.path), decision.spec)
    finally:
        self._next_open_decision = None


def _take_decision(self: MainWindow, path: str, spec):
    pending = getattr(self, "_next_open_decision", None)
    if pending is not None and Path(str(pending.path)) == Path(path) and pending.spec is spec:
        return pending
    return by_extension(path, spec)


def _current_decision(self: MainWindow, path: str):
    """The decision being dispatched for *path*, for a route to hand to
    ``_on_open_failed``; a plain by-extension one when called directly."""
    current = getattr(self, "_open_in_progress", None)
    if current is not None and Path(str(current.path)) == Path(path):
        return current
    return by_extension(path, None)


def _opened_by_content(self: MainWindow, path: str) -> str | None:
    """The content kind *path* is being opened by -- a rescue, or a file with
    no usable extension -- else ``None`` (by its extension).

    A route whose reader picks a parser by suffix (a table, a bead table, a
    ROI set) passes this on: after a rescue the name's parser has already
    failed, so the content's must be used, not the name's again.
    """
    decision = _current_decision(self, path)
    return decision.content if decision.content_based else None


def _on_open_failed(self: MainWindow, decision, message: str, report=None) -> None:
    """Every open route ends here on failure (rule 3 of ``core.open_resolution``).

        The content is checked once: a different known kind is opened instead,
        with a WARN naming both. Otherwise *report* shows the original error --
        one dialog, after the check -- and a content that is recognised but not
        opened (a macOS ``._`` file, say) is added to the message.
        """
    from minflux_viewer.core.format_sniff import KIND_LABELS
    from minflux_viewer.core.open_resolution import Outcome, rescue_after_failure
    from minflux_viewer.core.open_resolution import report as record

    if getattr(self, "_is_shutting_down", False):
        return
    name = decision.path.name
    attempted = decision.spec if isinstance(decision.spec, _formats.FormatSpec) else None
    first_line = (str(message).strip().splitlines() or [""])[0][:300]
    rescue = None
    if not decision.content_based:
        try:
            rescue = rescue_after_failure(decision.path, attempted, error=first_line)
        except Exception as exc:                      # noqa: BLE001 - the original error wins
            record("FAILED", name, f"content check failed: {exc!r}")
    as_what = f" as {attempted.label}" if attempted is not None else ""
    if rescue is not None and rescue.spec is not None:
        record("FAILED", name, f"{as_what.strip()}: {first_line}")
        what = KIND_LABELS.get(rescue.content or "", rescue.content)
        self._state.log(
            f"'{name}' could not be opened{as_what} ({first_line}); its content is "
            f"{what} — opening it as that instead.", "WARN")
        if rescue.spec is _formats.UNDETERMINED:
            _classify_json_in_background(self, str(decision.path), origin=rescue)
        else:
            _dispatch_decision(self, rescue)
        return
    if rescue is not None and rescue.outcome is Outcome.NOT_SUPPORTED:
        message = f"{message}\n\nThe file is {KIND_LABELS.get(rescue.content or '', '')}."
    record("FAILED", name, f"{as_what.strip()}: {first_line}".strip(": "))
    if report is None:
        self._on_file_load_failed(name, message)
    else:
        report(message)


def _classify_json_in_background(self: MainWindow, path: str, *,
                                 folder_drop: bool = False, target=None,
                                 origin=None) -> None:
    """Finish classifying a ``.json`` the bounded fast path could not decide.

        Whitespace padding, a first record longer than the fast-path read or an
        object whose deciding keys come late: the deep probe reads further --
        possibly the whole file -- so it runs off the UI thread, and the file
        is then opened as whatever it turned out to be. Nothing is guessed.
        ``folder_drop``: it came from a dropped folder, so a kind that a folder
        drop does not open (a sequence) is named in the Log instead.
        ``target``: the ``DatasetKey`` of the row it was dropped on; an
        annotation kind (filter preset, ROI set, sidecar) is then applied to
        that dataset -- by key, so a row closed or moved meanwhile is noticed --
        and never to whichever dataset happens to be active.
        ``origin``: the content-based decision (``BY-CONTENT`` or ``RESCUED``)
        this file is being opened by. It is carried through, so the open
        keeps its provenance and a failure then is final (no second rescue).
        """
    name = Path(path).name
    self._status_label.setText(f"Identifying {name}…")
    self._state.log(f"'{name}': classifying its content in the background "
                    "(the first 64 KiB did not decide what it is).", "INFO")

    def work(report):
        report(f"Classifying {name}")
        return _formats.resolve_open(path, deep=True, extension=".json")

    def failed(message: str) -> None:
        _load_failed_after_open(self, name, f"classifying its content: {message}")

    task = BackgroundTask(work, description=f"Classifying {name}", category="load")
    task.signals.done.connect(
        lambda spec, _p=path, _f=folder_drop, _t=target, _o=origin: _on_json_classified(
            self, _p, spec, folder_drop=_f, target=_t, origin=_o))
    task.signals.failed.connect(failed)
    self._begin_file_io(task)


@gui_action("Open file")
def _on_json_classified(self: MainWindow, path: str, spec, *,
                        folder_drop: bool = False, target=None,
                        origin=None) -> None:
    from minflux_viewer.core.open_resolution import Outcome
    from minflux_viewer.core.open_resolution import report as record

    if self._is_shutting_down:
        return
    if spec is _formats.UNDETERMINED:       # cannot happen after a deep probe
        spec = None
    record("CLASSIFIED", path, f"as {spec.label}" if spec is not None else "as nothing known")
    if folder_drop and spec is not None and not spec.folder_scan:
        record("SKIPPED", path, f"{spec.label}: a dropped folder opens data only")
        self._state.log(f"Folder dropped: not opened (not data): {Path(path).name}. "
                        "Open it on its own to view it.", "INFO")
        return
    row_handler = {
        _formats.OpenAction.ROI_MANAGER: "_drop_roi_file",
        _formats.OpenAction.FILTER_DIALOG: "_drop_filter_file",
        _formats.OpenAction.METADATA_RECIPE: "_drop_metadata_sidecar",
    }.get(spec.action) if spec is not None else None
    if target is not None and row_handler is not None:
        # Dropped on a dataset row: apply it there, never to the active one.
        idx = self._state.index_of(target)
        if idx is None:
            record("SKIPPED", path, "the dataset it was dropped on has been closed")
            self._state.log(
                f"'{Path(path).name}' was dropped on a dataset that has since been "
                "closed; it was not applied to any other.", "WARN")
            return
        getattr(self, row_handler)(idx, Path(path))
        return
    if target is not None:
        self._state.log(f"'{Path(path).name}' is not something to apply to a dataset — "
                        "opening it (the row it was dropped on is not used).")
    if origin is not None and spec is not None:
        from dataclasses import replace

        decision = replace(origin, spec=spec)
        if origin.outcome is Outcome.BY_CONTENT:
            # Its WARN names the kind, known only now.
            _act_on_decision(self, decision)
        else:
            # A rescue: its WARN was given when the first open failed.
            _dispatch_decision(self, decision)
        return
    _dispatch_open(self, path, spec)


def _dispatch_open(self: MainWindow, path: str, spec) -> None:
    """Open *path* as the format *spec* resolved for it.

        The decision behind it (by extension, or by content) is kept while the
        route starts, so the route's failure can go to ``_on_open_failed``.
        """
    decision = _take_decision(self, path, spec)
    previous = getattr(self, "_open_in_progress", None)
    self._open_in_progress = decision
    try:
        _run_route(self, path, spec)
    finally:
        self._open_in_progress = previous


def _run_route(self: MainWindow, path: str, spec) -> None:
    p   = Path(path)
    ext = p.suffix.lower()
    if spec is not None:
        action = spec.action
        if action is _formats.OpenAction.ROI_MANAGER:
            self._load_roi_json(path)
            return
        if action is _formats.OpenAction.FILTER_DIALOG:
            _open_filter_preset(self, path)
            return
        if action is _formats.OpenAction.METADATA_RECIPE:
            # A recipe needs a dataset to act on, so this asks which one --
            # every loaded dataset is offered and the match only picks the
            # default, because applying a saved processing to another copy
            # (or another dataset) is a legitimate thing to want.
            self._open_metadata_sidecar(path)
            return
        if action is _formats.OpenAction.MSR_READER:
            self._open_msr_dialog(path)
            return
        if action is _formats.OpenAction.IMAGE_VIEWER:
            if spec.key == "tiff":
                self._load_tiff(path)
            else:
                _load_image(self, path, spec.key)
            return
        if action is _formats.OpenAction.MBM_INFO:
            self._load_mbm_companion(path)
            return
        if action is _formats.OpenAction.SCRIPT_EDITOR:
            self._open_script_in_editor(path)
            return
        if action is _formats.OpenAction.SEQUENCE_VIEWER:
            self._open_sequence_file(path)
            return
        if action is _formats.OpenAction.METADATA_VIEWER:
            import json

            from minflux_viewer.plugins.msr_reader.json_view_dialog import JsonViewDialog

            @gui_action("View MSR metadata")
            def show_metadata(owner):
                succeeded = False
                try:
                    document = json.loads(Path(path).read_text(encoding="utf-8"))
                    window = JsonViewDialog(p.name, document)
                    from minflux_viewer.ui.common.modeless import show_modeless
                    show_modeless(window, owner)
                    _report_open("OPENED", p.name, "in the metadata viewer")
                    succeeded = True
                finally:
                    if not succeeded:
                        _report_open("FAILED", p.name, "opening the MSR metadata viewer")

            show_metadata(self)
            return
    # Datasets and tables: the loader of the format resolved above. A content
    # that contradicts the extension was already resolved by
    # ``core.open_resolution`` before this point.
    loader = _FMT_LOADERS.get(spec.key) if spec is not None else None
    if loader is None:
        from minflux_viewer.core.open_resolution import supported_extensions_text

        msg = (
            f"Unsupported file type: '{p.name}'  "
                f"(extension '{ext or '(none)'}' unrecognised and content could "
                f"not be identified).  Supported: {supported_extensions_text()}"
        )
        _report_open("SKIPPED", p.name, "not a type this application opens")
        self._state.log(msg, "WARN")
        self._status_label.setText(f"Skipped: {p.name} (unsupported type)")
        return
    getattr(self, loader)(path)


def _open_filter_preset(self: MainWindow, path: str) -> bool:
    """Append a filter preset's rows to the active dataset's Filter dialog.

        The preset is read and checked here, once -- its shape and every
        field value -- so a bad one goes through the common failure path (one
        dialog, a Log ERROR and its Console record) and no Filter dialog is
        opened for it. The checked rows are then handed to the dialog, which
        does not read the file again; a failure while adding them is final
        too. Returns whether the rows were added.
        """
    from minflux_viewer.core.filter_io import load_filter_json

    name = Path(path).name
    decision = _current_decision(self, path)
    try:
        rows = load_filter_json(path)
    except (OSError, ValueError) as exc:
        def report(message: str) -> None:
            self._state.log(f"Could not load filter preset '{name}': {message}", "ERROR")
            QMessageBox.critical(self, "Load error", message)
            self._status_label.setText("Load failed.")

        _on_open_failed(self, decision, str(exc), report=report)
        return False
    from minflux_viewer.ui.dialogs.filter_dialog import FilterDialog

    try:
        self._show_filter()
        dialog = self._filter_dlg            # the active dataset's, set by _show_filter
        if not isinstance(dialog, FilterDialog):
            raise RuntimeError("the Filter dialog could not be opened")
        added = dialog.append_filter_rows(rows, source=name)
    except (RuntimeError, TypeError, ValueError) as exc:
        _load_failed_after_open(self, name, f"adding its filters: {exc}")
        return False
    _report_open("OPENED", name, f"filter preset, {added} filter(s)")
    return True


def _open_sequence_file(self: MainWindow, path: str) -> None:
    """Show a MINFLUX acquisition sequence ``.json`` in the read-only viewer.

        A sequence describes how a measurement is run; it is not data, opens no
        dataset and is never attached to one. A damaged file reaches here too
        (it is recognised by shape) so the error names what is wrong with it.
        The file is a few tens of kB, read on this thread.
        """
    from minflux_viewer.core.acquisition_sequence import SequenceSource, load_sequence_file
    from minflux_viewer.ui.tools.sequence_viewer import open_sequence_window

    source = Path(path)
    decision = _current_decision(self, path)
    try:
        sequence = load_sequence_file(source)
    except (OSError, ValueError) as exc:
        def report(message: str) -> None:
            self._state.log(f"Could not open sequence '{source.name}': {message}", "ERROR")
            QMessageBox.warning(self, "MINFLUX sequence", message)
            self._status_label.setText(f"Not opened: {source.name}")

        _on_open_failed(self, decision, str(exc), report=report)
        return
    _report_open("OPENED", source, "in the sequence viewer")
    label = str(sequence.get("id") or source.stem)
    open_sequence_window(
        self, [SequenceSource(label, sequence, str(source))], title=source.name,
        source_key=f"file:{source.resolve()}", prefs=self._state.prefs)
    self._state.log(f"Opened MINFLUX sequence '{label}' ({len(sequence['Itr'])} iterations) "
                    f"from {source.name}.", "INFO")
    self._status_label.setText(f"Opened sequence {source.name}.")


def _open_script_in_editor(self: MainWindow, path: str) -> None:
    """Show a Python script in the Script Editor. Opening never runs it.

        A script that would fail, or is still being written, opens exactly like
        a working one: only reading the file can fail, and that goes through
        the common failure path (one dialog, a Log ERROR, its Console record).
        """
    name = Path(path).name
    decision = _current_decision(self, path)
    editor = self._show_script_editor()
    try:
        editor.open_script_file(path)
    except (OSError, SyntaxError, UnicodeDecodeError) as exc:
        def report(message: str) -> None:
            # The wording of the Open file boundary this used to reach.
            self._state.log(f"Open file failed: script '{name}': {message}", "ERROR")
            QMessageBox.critical(self, "Open file", message)
            self._status_label.setText("Open failed.")

        _on_open_failed(self, decision, str(exc), report=report)
        return
    _report_open("OPENED", name, "in the Script Editor (not run)")
    self._status_label.setText(f"Opened script {name}.")


def _route_path(self: MainWindow, path: str) -> None:
    """
        Route a path that may be a file OR a directory.

        A directory that is itself a dataset (a ``.zarr`` store, or one
        recognised by its content) opens as one; any other folder is scanned
        by its declared policy (``core.folder_policy.MAIN_WINDOW_FOLDER``).
        """
    p = Path(path)
    if p.is_dir():
        from minflux_viewer.core.open_resolution import Outcome, plan_open

        decision = plan_open(p)
        if decision.spec is not None or decision.outcome is Outcome.NOT_SUPPORTED:
            _act_on_decision(self, decision)
            return
        _open_folder(self, p)
        return
    self._route_file(path)


def _open_folder(self: MainWindow, folder: Path) -> None:
    """Open the data in a dropped (or named) folder, by its declared policy.

        Its direct children only; ``.zarr`` stores inside it are items; system
        files, links, sub-folders and other types are skipped and named in the
        Console. Kinds that are not data (images, sequences, scripts) are
        listed in the Log, not opened. Above the policy's limit the user
        confirms before anything opens.
        """
    from minflux_viewer.core.folder_policy import MAIN_WINDOW_FOLDER, scan_folder
    from minflux_viewer.core.open_resolution import report as record

    policy = MAIN_WINDOW_FOLDER
    scan = scan_folder(folder, policy)
    for line in scan.skipped_summary():
        record("SKIPPED", folder, line)
    found: list[Path] = []
    not_opened: list[Path] = []
    undecided: list[Path] = []          # .json the fast path cannot decide
    for item in scan.items:
        if item.is_dir():
            found.append(item)
            continue
        # The extension is not enough: a kind that shares one with data (a
        # sequence .json) declares by its format whether a folder drop opens
        # it. Each candidate is resolved -- a bounded read -- and its folder
        # policy applied.
        spec = _formats.resolve_open(item)
        if spec is _formats.UNDETERMINED:
            undecided.append(item)
            continue
        (found if spec is None or spec.folder_scan else not_opened).append(item)
    for item in not_opened:
        record("SKIPPED", item, "not data (open it on its own to view it)")
    if not_opened:
        self._state.log(
            f"Folder dropped: not opened (not data): "
            f"{', '.join(f.name for f in not_opened)}. Open them on their own "
            "to view them.", "INFO")
    if scan.truncated:
        self._state.log(
            f"Folder '{folder.name}' holds more than {policy.max_entries:,} entries; "
            "only the first were looked at.", "WARN")
    count = len(found) + len(undecided)
    if policy.confirm_above is not None and count > policy.confirm_above:
        if not _confirm_folder_open(self, folder, count):
            self._state.log(f"Folder dropped: opening {count} item(s) from "
                            f"'{folder.name}' cancelled.", "INFO")
            self._status_label.setText(f"Cancelled: {folder.name}")
            return
    if found:
        skipped = (f"; {len(scan.skipped)} other entries skipped (listed in the Console)"
                   if scan.skipped else "")
        self._state.log(
            f"Folder dropped: found {len(found)} supported file(s) in '{folder.name}'"
            f"{skipped}", "INFO")
        # Through the batch router, so a folder holding a data file
        # and its recipe pairs them exactly as dropping both does.
        self.route_paths([str(f) for f in found])
    # Classified off the UI thread, the folder policy applied when known.
    for item in undecided:
        _classify_json_in_background(self, str(item), folder_drop=True)
    if not found and not undecided:
        from minflux_viewer.core.open_resolution import supported_extensions_text

        if not_opened:
            msg = (f"Folder '{folder.name}' contains no supported files to open as "
                   "data (the files that are not data are named above).")
        else:
            msg = (f"Folder '{folder.name}' contains no supported files "
                   f"({supported_extensions_text()}).")
        if scan.skipped:
            msg += f" {len(scan.skipped)} entries skipped (listed in the Console)."
        self._state.log(msg, "WARN")
        self._status_label.setText(f"No supported files in folder: {folder.name}")


def _confirm_folder_open(self: MainWindow, folder: Path, count: int) -> bool:
    """Ask before a folder drop opens more than the policy's limit."""
    answer = QMessageBox.question(
        self, "Open folder",
        f"'{folder.name}' holds {count} files to open, each as its own dataset or "
        "window.\n\nOpen all of them?",
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        QMessageBox.StandardButton.No)
    return answer == QMessageBox.StandardButton.Yes


def _start_dataset_load(self: MainWindow, path: str, loader, *, kind: str) -> None:
    """Load one ordinary dataset without running its parser on Qt's thread."""
    import copy
    name = Path(path).name
    prefs = copy.deepcopy(self._state.prefs)
    apply_sidecar = self._sidecar_for_load(path)
    def work(report):
        report(f"Reading {name}")
        dataset = loader(path, prefs=prefs, apply_sidecar=apply_sidecar)
        report(f"Read {name}")
        return dataset
    task = BackgroundTask(
        work, description=f"Loading {name}", category="load"
    )
    decision = _current_decision(self, path)
    task.signals.done.connect(
        lambda dataset, _n=name, _k=kind: self._on_dataset_loaded(
            dataset, _n, _k
        )
    )
    task.signals.failed.connect(
        lambda message, _d=decision: _on_open_failed(self, _d, message)
    )
    self._begin_file_io(task)


def _on_dataset_loaded(self: MainWindow, dataset, name: str, kind: str) -> None:
    if self._is_shutting_down:
        return
    try:
        self._state.add_dataset(dataset)
    except Exception as exc:  # noqa: BLE001 - Qt callback boundary
        _load_failed_after_open(self, name, str(exc))
        return
    self._state.log(
        f"Opened {kind} '{name}' ({dataset.prop.num_loc:,} localizations).",
        "INFO",
    )
    _report_open("OPENED", name, f"{kind}, {dataset.prop.num_loc:,} localizations")
    self._status_label.setText(f"Opened {name}.")


def _load_failed_after_open(self: MainWindow, name: str, message: str) -> None:
    """A failure after the file itself was read (building or adding the
        dataset): nothing to rescue, so its record and the one error."""
    first_line = (str(message).strip().splitlines() or [""])[0][:300]
    _report_open("FAILED", name, first_line)
    self._on_file_load_failed(name, message)


def _on_file_load_failed(self: MainWindow, name: str, message: str) -> None:
    self._state.log(f"Failed to load '{name}': {message}", "ERROR")
    if not self._is_shutting_down:
        QMessageBox.critical(self, "Load error", message)
    self._status_label.setText("Load failed.")


def _load_mat(self: MainWindow, path: str) -> None:
    self._status_label.setText(f"Loading {Path(path).name}…")
    self._state.log(f"Opening .mat: {path}", "INFO")
    from minflux_viewer.core.loader_format_readers import load_dataset
    self._start_dataset_load(path, load_dataset, kind="MATLAB data")


def _load_npy(self: MainWindow, path: str) -> None:
    self._status_label.setText(f"Loading {Path(path).name}…")
    self._state.log(f"Opening .npy: {path}", "INFO")
    from minflux_viewer.core.loader_format_readers import load_npy
    self._start_dataset_load(path, load_npy, kind="NumPy data")


def _load_npz(self: MainWindow, path: str) -> None:
    self._status_label.setText(f"Loading {Path(path).name}…")
    self._state.log(f"Opening .npz: {path}", "INFO")
    from minflux_viewer.core.loader_format_readers import load_npz
    self._start_dataset_load(path, load_npz, kind="NumPy archive")


def _load_zarr(self: MainWindow, path: str) -> None:
    """Open a ``.zarr`` store off the UI thread.

        Reading one is CPU-bound (decompress, rebuild the structured array,
        normalize), which on a large acquisition is ~10 s. Doing that inline
        froze the whole window; the dataset is still ADDED on the UI thread,
        because everything downstream of ``add_dataset`` touches widgets.
        """
    name = Path(path).name
    self._state.log(f"Opening .zarr: {path}", "INFO")
    prefs = self._state.prefs
    def work(report):
        from minflux_viewer.core.minflux_zarr import load_minflux_zarr_project
        report(f"Reading {name}")
        project = load_minflux_zarr_project(path, prefs=prefs)
        report(f"Read {name}: {len(project.datasets)} dataset(s)")
        return project
    task = _ZarrIoTask(work, description=f"Opening {name}")
    decision = _current_decision(self, path)
    task.signals.stage.connect(
        lambda text: self._state.status_progress(text))
    task.signals.done.connect(
        lambda project: self._on_zarr_loaded(project, name))
    task.signals.failed.connect(
        lambda message, _d=decision: _on_open_failed(
            self, _d, message,
            report=lambda text: self._on_zarr_io_failed(name, text, "Load error")))
    self._begin_zarr_io(task)


def _begin_file_io(self: MainWindow, task, *, pool_name: str = "file-io") -> None:
    """Start heavy non-Qt work and retain it until its terminal signal."""
    from minflux_viewer.ui.common.background_tasks import shared_thread_pool
    self._status_label.setText(f"{task.description}…")
    self._state.status_progress(task.description)
    tasks = getattr(self, "_file_io_tasks", None)
    if tasks is None:
        tasks = self._file_io_tasks = []
    tasks.append(task)
    task.signals.finished.connect(lambda _t=task: self._finish_file_io(_t))
    shared_thread_pool(pool_name).start(task)


def _begin_zarr_io(self: MainWindow, task) -> None:
    """Compatibility wrapper for the former Zarr-only task runner."""
    if getattr(self, "_file_io_tasks", None) is None:
        self._file_io_tasks = []
    # Some extensions/tests use this list to pump the event loop until a
    # store finishes. Keep it as an alias, not a second ownership registry.
    self._zarr_io_tasks = self._file_io_tasks
    self._begin_file_io(task, pool_name="zarr-io")


def _finish_file_io(self: MainWindow, task) -> None:
    try:
        getattr(self, "_file_io_tasks", []).remove(task)
    except ValueError:
        pass


def _finish_zarr_io(self: MainWindow, task) -> None:
    """Compatibility wrapper for the former Zarr-only task runner."""
    self._finish_file_io(task)


def _on_zarr_io_failed(self: MainWindow, name: str, message: str, title: str) -> None:
    self._state.log(f"Failed: '{name}': {message}", "ERROR")
    if not self._is_shutting_down:
        QMessageBox.critical(self, title, message)
    self._status_label.setText(f"{title}.")


def _on_zarr_loaded(self: MainWindow, project, name: str) -> None:
    """Install a loaded project — on the UI thread, where widgets live."""
    if self._is_shutting_down:
        return
    try:
        grouped = bool(project.manifest.get("is_overlay")) and len(project.datasets) > 1
        previous = self._state.suspend_auto_render
        if grouped:
            self._state.suspend_auto_render = True
        indices = []
        try:
            for dataset in project.datasets:
                indices.append(self._state.add_dataset(dataset))
        finally:
            self._state.suspend_auto_render = previous
        self._restore_zarr_rois(project.roi_records, project.manifest, indices)
        if grouped and indices and self._state.prefs.get("data", {}).get("show_render", True):
            self._show_render(indices[0])
    except Exception as exc:                                # noqa: BLE001
        # Read, but not installed: final, with its record (nothing to rescue).
        _report_open("FAILED", name, (str(exc).strip().splitlines() or [""])[0][:300])
        self._on_zarr_io_failed(name, str(exc), "Load error")
        return
    self._state.log(
        f"Opened '{name}': {len(project.datasets)} dataset(s).")
    _report_open("OPENED", name, f"Zarr, {len(project.datasets)} dataset(s)")
    self._status_label.setText(f"Opened {name}.")


def _restore_zarr_rois(self: MainWindow, records, manifest: dict, dataset_indices) -> None:
    """Restore portable project ROI records into the session-level store."""
    if not records:
        return
    from minflux_viewer.core.roi import RoiRecord
    members = list(manifest.get("datasets") or [])
    id_to_idx = {
        str(spec.get("id")): int(idx)
        for spec, idx in zip(members, dataset_indices)
    }
    existing = {record.id for record in self._state.rois.records}
    added = 0
    for payload in records:
        if not isinstance(payload, dict):
            continue
        values = dict(payload)
        dataset_id = str(values.pop("dataset_id", "") or "")
        context = dict(values.get("context") or {})
        if dataset_id in id_to_idx:
            context["dataset_idx"] = id_to_idx[dataset_id]
        values["context"] = context
        try:
            record = RoiRecord(**values)
        except (TypeError, ValueError):
            continue
        if record.id not in existing:
            self._state.rois.add(record)
            existing.add(record.id)
            added += 1
    if added:
        # Same contract as the sidecar path: the ROIs are visible in the
        # Manager, concatenated with whatever it already held.
        self._show_roi_manager()
        self._state.log(f"Restored {added} ROI(s) into the ROI Manager.")


def _load_mbm_companion(self: MainWindow, path: str) -> None:
    """Open a standalone ``_mbm`` bead table in the MBM info window.

        ``.mat`` / ``.npy`` / ``.json`` / ``.csv`` cannot hold localizations and
        their bead reference together, so the MSR reader writes the beads as a
        companion file. It is not a dataset -- loading it as one produced an
        error or an empty dataset -- so it goes straight to the same window
        *View mbm info...* opens for a loaded dataset.
        """
    name = Path(path).name
    self._status_label.setText(f"Loading {name}…")
    self._state.log(f"Opening MBM companion: {path}", "INFO")
    content = _opened_by_content(self, path)
    def work(report):
        from minflux_viewer.core.mbm_file import read_mbm_companion
        from minflux_viewer.plugins.msr_reader.beads_drift import extract_bead_drift
        report(f"Reading {name}")
        points, metadata = read_mbm_companion(path, content=content)
        beads = extract_bead_drift(points, metadata.get("points_by_gri"), metadata.get("used"))
        return points, beads, metadata
    task = BackgroundTask(
        work, description=f"Loading {name}", category="load"
    )
    decision = _current_decision(self, path)
    task.signals.done.connect(
        lambda result, _n=name: self._on_mbm_companion_loaded(_n, result)
    )
    task.signals.failed.connect(
        lambda message, _d=decision: _on_open_failed(self, _d, message)
    )
    self._begin_file_io(task)


def _on_mbm_companion_loaded(self: MainWindow, name: str, result) -> None:
    if self._is_shutting_down:
        return
    points, beads, metadata = result
    if not beads:
        msg = (f"'{name}' is an MBM bead table but carries no usable bead "
                   "traces (no gri / xyz / tim rows).")
        _report_open("SKIPPED", name, "MBM bead table without usable bead traces")
        self._state.log(msg, "WARN")
        QMessageBox.information(self, "MBM companion", msg)
        self._status_label.setText(f"Skipped: {name} (no bead traces)")
        return
    from minflux_viewer.ui.common.modeless import show_modeless
    from minflux_viewer.ui.tools.mbm_info_window import MbmInfoWindow
    # No localizations accompany a companion file, so there is no data
    # region box to draw the beads against.
    try:
        win = MbmInfoWindow(
            name, beads, data_bounds_nm=None, acquisition_rois=metadata.get("acquisition_rois", ()),
            prefs=self._state.prefs)
        show_modeless(win, self)
    except (KeyError, IndexError, RuntimeError, TypeError, ValueError) as exc:
        _load_failed_after_open(self, name, f"showing its beads: {exc}")
        return
    self._state.log(
        f"Opened MBM companion '{name}': {len(beads)} bead(s), "
            f"{int(points.size):,} recorded position(s).")
    _report_open("OPENED", name, f"MBM bead table, {len(beads)} bead(s)")
    self._status_label.setText(f"MBM info: {name}")


def _load_csv(self: MainWindow, path: str) -> None:
    # CSV/TSV/TXT all go through the smart spreadsheet importer.
    self._load_spreadsheet(path)


def _load_spreadsheet(self: MainWindow, path: str) -> None:
    # A table this application wrote is recognised by its headers and loaded
    # directly; anything else opens the column-mapping dialog (pre-filled
    # from a value-based best guess of x/y/z/tid/tim + units) so the user
    # confirms the mapping — never a silent *generic* import.
    self._status_label.setText(f"Loading {Path(path).name}…")
    self._state.log(f"Opening spreadsheet: {path}", "INFO")
    from minflux_viewer.ui.dialogs.spreadsheet_import_dialog import minflux_direct_load_kind
    # After a rescue the name's table reader has already failed (a CSV named
    # .xlsx): the content it was rescued as picks the reader from here on.
    content = _opened_by_content(self, path)
    kind = minflux_direct_load_kind(path, content=content)
    if kind is not None:
        from minflux_viewer.core.loader_format_readers import load_csv
        self._state.log(
            f"'{Path(path).name}': canonical MINFLUX {kind} table — "
                "loading directly, no column mapping needed.",
            "INFO",
        )
        self._start_dataset_load(path, load_csv, kind="spreadsheet")
        return
    import copy

    from minflux_viewer.core.spreadsheet_loader import read_table_preview
    prefs = copy.deepcopy(self._state.prefs)
    apply_sidecar = self._sidecar_for_load(path)
    name = Path(path).name
    def work(report):
        report(f"Reading spreadsheet preview for {name}")
        return read_table_preview(path, content=content)
    task = BackgroundTask(
        work, description=f"Inspecting {name}", category="load"
    )
    decision = _current_decision(self, path)
    task.signals.done.connect(
        lambda table, _p=prefs, _s=apply_sidecar: self._on_spreadsheet_preview(
            table, _p, _s
        )
    )
    task.signals.failed.connect(
        lambda message, _d=decision: _on_open_failed(self, _d, message)
    )
    self._begin_file_io(task)


def _on_spreadsheet_preview(self: MainWindow, table, prefs: dict, apply_sidecar: bool) -> None:
    if self._is_shutting_down:
        return
    from minflux_viewer.ui.dialogs.spreadsheet_import_dialog import (
        SpreadsheetMappingDialog,
        build_spreadsheet_dataset,
    )
    dialog = SpreadsheetMappingDialog(table, prefs=prefs, parent=self)
    name = Path(table.path).name
    if dialog.exec() != QDialog.DialogCode.Accepted:
        _report_open("SKIPPED", name, "spreadsheet import cancelled by the user")
        self._status_label.setText("Spreadsheet import cancelled.")
        return
    spec = dialog.dataset_build_spec()
    def work(report):
        report(f"Building dataset from {name}")
        return build_spreadsheet_dataset(
            table, spec, prefs=prefs, apply_sidecar=apply_sidecar
        )
    task = BackgroundTask(
        work, description=f"Importing {name}", category="load"
    )
    task.signals.done.connect(
        lambda dataset, _n=name: self._on_dataset_loaded(
            dataset, _n, "spreadsheet"
        )
    )
    task.signals.failed.connect(
        lambda message, _n=name: _load_failed_after_open(self, _n, message)
    )
    self._begin_file_io(task)


def _open_image_viewer(self: MainWindow, source, key: str, *, initial_series_index: int | None = None) -> None:
    """Show *source* (a TIFF or OBF image source) in a TIFF viewer window,
        de-duplicated by *key* (normally one key per file). The window owns /
        closes the source; a multi-series source can switch series in-window.
        When a file already has an image window, *initial_series_index* selects
        the requested series in that existing window and the replacement source
        is closed immediately.
        """
    existing = self._tiff_windows.get(key)
    if existing is not None:
        try:
            if initial_series_index is not None:
                existing.set_series_index(int(initial_series_index))
            existing.show()
            existing.raise_()
            existing.activateWindow()
            if getattr(existing, "_source", None) is not source:
                source.close()
            return
        except RuntimeError:
            self._tiff_windows.pop(key, None)
    from minflux_viewer.ui.tools.tiff_viewer_window import TiffViewerWindow
    win = TiffViewerWindow(source, state=self._state)
    win.destroyed.connect(lambda _=None, k=key: self._tiff_windows.pop(k, None))
    self._tiff_windows[key] = win
    win.show()
    self._place_new_window(win)
    win.raise_()
    win.activateWindow()
    meta = source.metadata
    self._state.log(
        f"Opened image viewer: "
            f"{getattr(source, 'display_name', None) or Path(source.path).name} "
            f"[{meta.image_name}]  |  "
            f"axes={meta.axes}  |  shape={meta.shape}  |  dtype={meta.dtype}",
        "INFO",
    )


#: Image kinds the viewer opens: registry key -> (module, source class, noun).
_IMAGE_SOURCES: dict[str, tuple[str, str, str]] = {
    "tiff": ("minflux_viewer.core.tiff_source", "TiffImageSource", "TIFF"),
    "raster_image": ("minflux_viewer.core.raster_image_source", "RasterImageSource", "image"),
    "hdf5_image": ("minflux_viewer.core.hdf5_image_source", "Hdf5ImageSource", "HDF5 image"),
    "vector_image": ("minflux_viewer.core.vector_image_source", "VectorImageSource", "drawing"),
}


def _load_tiff(self: MainWindow, path: str) -> None:
    _load_image(self, path, "tiff")


def _load_image(self: MainWindow, path: str, kind: str = "tiff") -> None:
    """Open an image file in the standalone image viewer (never a dataset)."""
    module_name, class_name, noun = _IMAGE_SOURCES[kind]
    self._status_label.setText(f"Opening {noun} {Path(path).name}…")
    self._state.log(f"Opening {noun}: {path}", "INFO")
    resolved = str(Path(path).resolve())
    decision = _current_decision(self, path)
    def work(report):
        from importlib import import_module
        report(f"Reading {noun} metadata for {Path(path).name}")
        return getattr(import_module(module_name), class_name)(path)
    task = BackgroundTask(
        work,
        description=f"Opening {noun} {Path(path).name}",
        category="load",
        discard_result=lambda source: source.close(),
    )
    task.signals.done.connect(
        lambda source, _p=path, _r=resolved: self._on_tiff_source_loaded(
            source, _p, _r
        )
    )
    task.signals.failed.connect(
        lambda message, _d=decision: _on_open_failed(self, _d, message)
    )
    self._begin_file_io(task)


def _on_tiff_source_loaded(self: MainWindow, source, path: str, resolved: str) -> None:
    if self._is_shutting_down:
        source.close()
        return
    try:
        # One window per file; multi-series files switch via the in-window
        # Series dropdown (no separate chooser dialog).
        self._open_image_viewer(source, f"{resolved}#img")
    except Exception as exc:  # noqa: BLE001 - Qt callback boundary
        # The first plane is read as the window is built: a file whose
        # metadata read but whose pixels do not fails here, and that is final
        # (same kind, nothing to rescue). A window that failed has released
        # itself and the source; closing the source again is harmless.
        source.close()
        _load_failed_after_open(self, Path(path).name, str(exc))
        return
    try:
        self._state._record_recent(resolved)
        self._mark_recent_menu_stale()
    except (OSError, RuntimeError, TypeError, ValueError):
        pass                    # a recent-files entry is not worth failing an open
    _report_open("OPENED", path, "in the image viewer")
    self._status_label.setText(f"Image opened: {Path(path).name}")


def _load_json(self: MainWindow, path: str) -> None:
    self._status_label.setText(f"Loading {Path(path).name}…")
    self._state.log(f"Opening JSON: {path}", "INFO")
    # Which kind of JSON this is was decided by the format registry before it
    # was routed here: a ROI set never reaches this loader.
    source = Path(path)
    if source.stat().st_size >= 1 << 30:
        from minflux_viewer.core.export_size import format_file_size
        choice = QMessageBox.warning(
            self,
            "Very large JSON dataset",
            f"{source.name} is {format_file_size(source.stat().st_size)}.\n\n"
                "JSON must decode every textual field before the numeric arrays "
                "can be reconstructed. Loading can take minutes and the viewer "
                "may be temporarily unresponsive. Zarr, MAT or NumPy is normally "
                "a better working format.\n\nOpen it anyway?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if choice != QMessageBox.StandardButton.Yes:
            _report_open("SKIPPED", source, "very large JSON, cancelled by the user")
            self._status_label.setText("JSON load cancelled.")
            return
    from minflux_viewer.core.loader_format_readers import load_json
    self._start_dataset_load(path, load_json, kind="JSON data")


def _load_roi_json(self: MainWindow, path: str) -> None:
    """Load a native ROI-set file (.json / .roi / .zip) into the ROI Manager,
        attaching the ROIs to the active dataset and revealing them."""
    decision = _current_decision(self, path)
    try:
        records = self._state.rois.load(path, content=_opened_by_content(self, path))
    except Exception as exc:
        def report(message: str) -> None:
            self._state.log(f"Failed to load ROI file '{Path(path).name}': {message}",
                            "ERROR")
            QMessageBox.critical(self, "Open ROI set", message)
            self._status_label.setText("Load failed.")

        _on_open_failed(self, decision, str(exc), report=report)
        return
    _report_open("OPENED", path, f"ROI set, {len(records)} ROI(s)")
    idx = self._state.active_idx
    from minflux_viewer.core.roi_scope import with_owner
    for r in records:
        ctx = dict(r.context) if isinstance(r.context, dict) else {}
        if isinstance(idx, int):
            # The records are already in the store, held by key: retarget
            # the key, not a position the store has already replaced.
            ctx = with_owner(ctx, idx, self._state)
        # An ImageJ .roi/.zip carries no family, and neither does a native
        # set saved before scoping existed; both are spatial. Only fill it
        # in when absent, so a saved histogram band keeps its own family.
        ctx.setdefault("source_view", "render")
        r.context = ctx
        r.selection_dirty = True
    self._state.rois.set_show_all(True)
    if records:
        self._state.rois.select([r.id for r in records])
    self._show_roi_manager()
    self._state.log(f"Loaded {len(records)} ROI(s) from {Path(path).name}.")
    self._status_label.setText("Ready.")


def apply_metadata_to_dataset(self: MainWindow, idx: int, meta: dict, source: str) -> bool:
    """Apply a parsed recipe to dataset *idx* and bring the UI in line.

        ⚠ ``apply_metadata_recipe`` only writes ROI records into
        ``ds.metadata``; it is ``_post_load_finalize`` that puts them in the ROI
        Manager, and that runs at *dataset-load* time. Applying a recipe to an
        already-loaded dataset therefore reported "3 ROI(s)" and left the
        Manager empty. Every apply path goes through here so the ROIs and the
        filter dialog actually appear.
        """
    from minflux_viewer.core.loader_metadata_recipe import apply_metadata_recipe
    if not (0 <= idx < len(self._state.datasets)):
        return False
    ds = self._state.datasets[idx]
    try:
        applied = apply_metadata_recipe(ds, meta)
    except Exception as exc:
        self._state.log(f"Processing metadata '{source}' on '{ds.name}': {exc}",
                        "ERROR")
        QMessageBox.critical(self, "Apply processing metadata", str(exc))
        return False
    if not applied:
        self._state.log(
            f"Processing metadata '{source}' on '{ds.name}': nothing to "
                "apply (empty recipe).", "WARN")
        return True
    self._state.log(
        f"Applied '{source}' to '{ds.name}': " + ", ".join(applied) + ".",
        dataset_idx=idx)
    self._state.notify_filter_changed(idx)
    self._state.notify_calibration_changed(idx)
    self._restore_saved_rois(ds, idx)
    self._show_saved_filters(ds, idx)
    self._refresh_overlay_windows()
    return True


def _remember_pending_metadata(self: MainWindow, path, meta: dict) -> None:
    """Hold one recipe for a dataset not yet loaded (points 3.1 / 4).

        Deliberately inert: nothing is opened, no Filter dialog, no ROI Manager
        — there is no dataset for them to describe yet.
        """
    previous = self._pending_metadata
    self._pending_metadata = (Path(path), dict(meta))
    if previous:
        self._state.log(
            f"Processing metadata '{Path(path).name}' held; replaced the "
                f"pending '{previous[0].name}' (only one is kept).", "WARN")
    else:
        self._state.log(
            f"Processing metadata '{Path(path).name}' held — it will be "
                "applied to the next matching dataset loaded, and discarded "
                "otherwise.")


def _take_pending_metadata(self: MainWindow, ds) -> tuple:
    """Consume the pending recipe for a just-added *ds*, or drop it.

        The lifetime is one dataset load, by design: the expected next action
        after loading a recipe is loading its data. Anything else and the
        recipe is discarded (reported to the Log, never a dialog).
        """
    pending = self._pending_metadata
    if not pending:
        return ()
    from minflux_viewer.core.metadata_match import match_kind
    path, meta = pending
    self._pending_metadata = ()
    kind = match_kind(meta, ds)
    if kind is None:
        self._state.log(
            f"Pending processing metadata '{path.name}' discarded — "
                f"'{getattr(ds, 'name', '?')}' does not match it.", "WARN")
        return ()
    return path, meta, kind


def _sidecar_for_load(self: MainWindow, path) -> bool:
    """Whether the recipe beside *path* may be applied — asks if needed.

        Point 1: a sidecar is never restored silently. The question is asked
        **before** the data is read, so the answer is simply passed to the
        loader and nothing has to be undone afterwards. A sidecar named in the
        same drop is not asked about — dropping both files IS the answer.
        """
    from minflux_viewer.core.loader_metadata_recipe import read_metadata_sidecar
    found = read_metadata_sidecar(path)
    if found is None:
        return False
    side, meta = found
    key = str(side.resolve()).casefold()
    if key in self._batch_sidecars:
        self._batch_sidecars_used.add(key)
        # Its own record: the batch skips a sidecar its data consumed.
        _report_open("OPENED", side.name,
                     f"processing metadata, applied to '{Path(path).name}' as it loads")
        self._state.log(
            f"'{side.name}' was dropped together with its data — applying "
                "it without asking.")
        return True
    from minflux_viewer.ui.dialogs.metadata_apply_dialog import LOAD, ask_load_sidecar
    choice = ask_load_sidecar(self, Path(path).name, side.name, meta)
    if choice != LOAD:
        self._state.log(
            f"Processing metadata '{side.name}' skipped by the user; "
                f"'{Path(path).name}' opened unprocessed.")
        return False
    return True


def _open_metadata_sidecar(self: MainWindow, path: str) -> None:
    """A recipe dropped on the main window: ask which dataset it acts on."""
    from minflux_viewer.core.loader_metadata_recipe import read_metadata_file
    from minflux_viewer.ui.dialogs.metadata_apply_dialog import APPLY, KEEP, ask_apply_metadata
    name = Path(path).name
    decision = _current_decision(self, path)
    meta = read_metadata_file(path)
    if meta is None:
        def report(message: str) -> None:
            self._state.log(f"'{name}' {message}.", "ERROR")
            self._status_label.setText(f"Skipped: {name}")

        _on_open_failed(self, decision, "is not a readable processing metadata file",
                        report=report)
        return
    choice, index = ask_apply_metadata(self, name, meta, self._state.datasets)
    if choice == APPLY and index is not None:
        target = self._state.datasets[index].name if 0 <= index < len(self._state.datasets) else "?"
        if self.apply_metadata_to_dataset(index, meta, name):
            _report_open("OPENED", name, f"processing metadata, applied to '{target}'")
        else:                            # reported by apply_metadata_to_dataset
            _report_open("FAILED", name, f"processing metadata could not be applied to '{target}'")
        self._status_label.setText(f"Applied {name}.")
        return
    if choice == KEEP:
        self._remember_pending_metadata(path, meta)
        _report_open("OPENED", name, "processing metadata, held for the next dataset loaded")
        self._status_label.setText(f"Holding {name}.")
        return
    _report_open("SKIPPED", name, "processing metadata, cancelled by the user")
    self._state.log(f"Processing metadata '{name}' cancelled.")
    self._status_label.setText(f"Cancelled: {name}")


def drop_file_on_dataset(self: MainWindow, idx: int, path: str) -> bool:
    """Apply a dropped file to the dataset at *idx*.  Returns True if handled.

        Dropping **onto a dataset** means "use this file on *that* dataset",
        which is a different verb from dropping on the main window ("open this").
        Four kinds are understood, all of them things that modify or annotate an
        existing dataset rather than create one:

        * a **filter preset** JSON → its rows are appended to that dataset's filter
        * a **ROI set** (native JSON, ImageJ ``.roi`` or a RoiSet ``.zip``) → the
          ROIs load into the ROI Manager retargeted to that dataset
        * a **metadata sidecar** JSON → its processing recipe (Z scaling factor / transform /
          filters) is applied to that dataset
        * a **TIFF** → mapped as a confocal signal, like *Map confocal signal…*

        Anything else is refused here and reported, rather than silently falling
        through to "open as a new dataset" — which would ignore the row the user
        aimed at.
        """
    if not (0 <= idx < len(self._state.datasets)):
        return False
    p = Path(path)
    ext = p.suffix.lower()
    ds = self._state.datasets[idx]
    if ext in (".tif", ".tiff"):
        return self._drop_confocal_tiff(idx, p)
    # ⚠ Compound suffix first: a ``.zarr.zip`` is a sealed dataset store,
    # not a RoiSet archive, and both end in ``.zip``.
    if p.name.lower().endswith(".zarr.zip"):
        ext = ".zarr.zip"
    elif ext in (".roi", ".zip"):
        return self._drop_roi_file(idx, p)
    if ext == ".json":
        # Resolve by content through the format registry -- the one table, in
        # its declared order, that opening the file uses too (this route used
        # to keep its own ROI -> filter -> sidecar order).
        try:
            spec = _formats.resolve_open(p)
        except Exception as exc:
            _report_open("FAILED", p.name, f"dropped on '{ds.name}': {exc}")
            self._state.log(f"Drop on '{ds.name}': could not read '{p.name}': {exc}",
                            "ERROR")
            return False
        action = spec.action if spec is not None else None
        if action is _formats.OpenAction.UNDETERMINED:
            # Classified off the UI thread; the row's dataset is carried by
            # key, so an annotation kind still lands on THIS dataset.
            self._state.log(
                f"Drop on '{ds.name}': '{p.name}' needs a fuller read to tell what it "
                "is; it is applied here once identified.")
            _classify_json_in_background(self, str(p), target=self._state.key_at(idx))
            return True
        if action is _formats.OpenAction.ROI_MANAGER:
            return self._drop_roi_file(idx, p)
        if action is _formats.OpenAction.FILTER_DIALOG:
            return self._drop_filter_file(idx, p)
        if action is _formats.OpenAction.METADATA_RECIPE:
            return self._drop_metadata_sidecar(idx, p)
        # Not an annotation kind -- it may still be a data file, an MBM
        # companion or a sequence, so let the open path decide rather than
        # refusing a .json the application can read.
    # Not an apply-to-a-dataset kind. If the application can open it at
    # all, open it -- the row is simply not a meaningful target for a data
    # file, which the Log says rather than leaving the drop looking broken.
    if ext in _SCRIPT_EXTS:
        self._state.log(
            f"Drop on '{ds.name}': '{p.name}' is a Python script — opening it "
                "in the Script Editor (the row it was dropped on is not used).")
        self._route_path(str(p))
        return True
    if ext in _SUPPORTED_EXTS or (p.is_dir() and ext == ".zarr"):
        spec = _formats.resolve_open(p) if p.is_file() else None
        if spec is not None and spec.action is _formats.OpenAction.IMAGE_VIEWER:
            self._state.log(
                f"Drop on '{ds.name}': '{p.name}' is an image — opening it in the "
                    "image viewer (the row it was dropped on is not used).")
        else:
            self._state.log(
                f"Drop on '{ds.name}': '{p.name}' is a data file — opening it "
                    "as a new dataset (the row it was dropped on is not used).")
        self._route_path(str(p))
        return True
    _report_open("SKIPPED", p.name, f"dropped on '{ds.name}': cannot be applied to a dataset")
    self._state.log(
        f"Drop on '{ds.name}': '{p.name}' cannot be applied to a dataset "
            "(drop it on the main window to open it).", "WARN")
    return False


def _drop_filter_file(self: MainWindow, idx: int, path: Path) -> bool:
    """Append a dropped filter preset to the row's dataset."""
    # The filter dialog is dataset-owned and keyed by the ACTIVE index, so
    # the dropped-on dataset has to become active for its rows to land there.
    self._state.set_active(idx)
    if not _open_filter_preset(self, str(path)):
        return True                      # handled: the error was reported once
    self._state.log(
        f"Filters from '{path.name}' added to "
            f"'{self._state.datasets[idx].name}'.", dataset_idx=idx)
    return True


def _drop_roi_file(self: MainWindow, idx: int, path: Path) -> bool:
    """Load a dropped ROI set into the ROI Manager, targeting the row's dataset."""
    self._state.set_active(idx)       # _load_roi_json retargets to the active one
    self._load_roi_json(str(path))
    return True


def _drop_metadata_sidecar(self: MainWindow, idx: int, path: Path) -> bool:
    """Apply a dropped processing recipe to the row's dataset, once confirmed.

        The row already names the target, so this asks only *whether* to apply
        — never silently, because a recipe changes Z scaling, filters and ROIs.
        """
    from minflux_viewer.core.loader_metadata_recipe import read_metadata_file
    from minflux_viewer.core.metadata_match import is_snapshot_recipe, match_kind, recipe_summary
    from minflux_viewer.ui.dialogs.metadata_apply_dialog import SNAPSHOT_WARNING
    ds = self._state.datasets[idx]
    meta = read_metadata_file(path)
    if meta is None:
        _report_open("FAILED", path, "not a readable processing metadata file")
        self._state.log(
            f"'{path.name}' is not a readable processing metadata file.",
            "ERROR")
        return False
    text = (f"Apply the processing in '{path.name}' to '{ds.name}'?\n\n"
                f"{recipe_summary(meta)}")
    if match_kind(meta, ds) is None:
        text += ("\n\nThis recipe does not identify this dataset — it was "
                     "saved for other data. Filters and ROIs are added to what "
                     "the dataset already has.")
    if is_snapshot_recipe(meta):
        text += f"\n\n⚠ {SNAPSHOT_WARNING}"
    answer = QMessageBox.question(
        self, "Apply processing metadata", text,
        QMessageBox.StandardButton.Apply | QMessageBox.StandardButton.Cancel,
        QMessageBox.StandardButton.Apply,
    )
    if answer != QMessageBox.StandardButton.Apply:
        _report_open("SKIPPED", path, "processing metadata, cancelled by the user")
        self._state.log(f"Processing metadata '{path.name}' cancelled.")
        return True
    applied = self.apply_metadata_to_dataset(idx, meta, path.name)
    _report_open("OPENED" if applied else "FAILED", path,
                 f"processing metadata, {'applied' if applied else 'not applied'} "
                 f"to '{ds.name}'")
    return applied


def _drop_confocal_tiff(self: MainWindow, idx: int, path: Path) -> bool:
    """Map a dropped TIFF onto the row's dataset as a confocal signal attribute."""
    from minflux_viewer.core.confocal_mapping import candidates_from_tiff
    from minflux_viewer.ui.analysis.confocal_mapping_dialog import (
        ConfocalMappingOptionsDialog,
        apply_confocal_mapping_options,
    )
    ds = self._state.datasets[idx]
    try:
        candidates = candidates_from_tiff(path, ds)
    except Exception as exc:
        self._state.log(f"Confocal TIFF '{path.name}' on '{ds.name}': {exc}", "ERROR")
        QMessageBox.critical(self, "Map confocal signal", str(exc))
        return False
    if not candidates:
        self._state.log(
            f"Confocal TIFF '{path.name}': no plane overlaps '{ds.name}'.", "WARN")
        QMessageBox.information(
            self, "Map confocal signal",
            f"'{path.name}' has no calibrated image plane overlapping "
                f"'{ds.name}'.\n\nA TIFF must carry a pixel size (OME / ImageJ / "
                "TIFF resolution tags) and cover the dataset's coordinates.",
        )
        return False
    dialog = ConfocalMappingOptionsDialog(
        candidates, self,
        reserved_names=set(ds.attr.keys()) | set(ds.mfx_raw.keys()),
    )
    if dialog.exec() != QDialog.DialogCode.Accepted:
        return True                      # handled: the user cancelled
    try:
        results = apply_confocal_mapping_options(ds, path, dialog.options(), self)
    except Exception as exc:
        self._state.log(f"Confocal signal mapping failed for '{ds.name}': {exc}",
                        "ERROR")
        QMessageBox.warning(self, "Map confocal signal", str(exc))
        return False
    if results:
        self._state.notify_attributes_changed(idx)
        for result in results:
            self._state.log(
                f"Mapped confocal signal '{result.attribute_name}' from "
                    f"'{path.name}' onto '{ds.name}': {result.finite_count:,}/"
                    f"{result.total_count:,} localizations in bounds.",
                dataset_idx=idx,
            )
    return True
