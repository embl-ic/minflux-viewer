"""
minflux_viewer.ui.analysis.particle_average_dialog
==========================================
**Particle averaging** tool (Analyze › Segmentation › Particle Average…).

A **particle accumulator**: collect detected particles (box ROIs) from the active
dataset, keep **independent re-zeroed copies** inside the dialog, then keep
appending from further datasets/files so particles from many acquisitions
accumulate into one pool that is averaged together.

Workflow:
1. Detect on a dataset (e.g. Convolution / NPC detection) so box ROIs land
   in the ROI Manager; select the rows here and **Collect** — each ROI's
   localizations are cropped, **re-zeroed** (XY to the box centre, Z to the median)
   and stored as an independent copy with their ``tid`` / sub-unit ``unit_id``
   (labels are unaffected by the coordinate re-zero, so they travel with the
   particle). The source dataset can then be closed.
2. Load the next dataset, detect, **Collect** again — the pool grows.
3. Pick an **Average method** and **Run Average** — the accumulated particles are
   pooled into one averaged super-particle (render view, 3-D-ready).

Average methods:
  * *template-free* — reference-free image alignment;
  * *template-provided* — align to a geometry template;
  * *NPC two-ring model fit* — parametric 8-corner two-ring maximum-likelihood
    fit (``analysis.npc_geomfit``), started from the fitted double-ring axis and
    from +Z, optionally seeded from LoG sub-units.

Modeless / non-owned per the project window convention.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from minflux_viewer.analysis import conv_segmentation as cs
from minflux_viewer.analysis import particle_average as pa
from minflux_viewer.analysis import particle_overlap as po
from minflux_viewer.analysis import particle_stats as pstats
from minflux_viewer.analysis.npc_geomfit import DEFAULT_INTER_BOUNDS
from minflux_viewer.core.app_state import format_progress_bar
from minflux_viewer.core.computation_snapshot import readonly_array
from minflux_viewer.core.particle_extract import (
    extract_particles,
    load_any_dataset,
    records_from_roi_json,
    source_identity,
)
from minflux_viewer.core.particle_set import ParticleData, load_particle_set, save_particle_set
from minflux_viewer.core.roi_selection import rectangle_bounds
from minflux_viewer.ui.common.background_tasks import (
    BackgroundTask,
    BackgroundTaskSignals,
    detach_task_signals,
)

_TEMPLATE_MODELS = ("ring", "disk", "gaussian", "npc")
#: Methods that align images (rotation search + finite-field shift).
_IMAGE_METHODS = ("free", "template", "npc_free")
#: The NPC-assisted reference's symmetry.
_NPC_FOLD = 8
#: Image methods' double-ring axial correction: the tilt cap searched, and the
#: ring separation asserted (nm, at the data's axial scale).
_RING_TILT_MAX_DEG = 30.0
_RING_INTER_MIN_NM = 30.0
#: Largest XY shift after a successful ring centring (nm; 0 = no limit): about a
#: fifth of a 100 nm pore. A trial default (the NPC check's D3); recorded per run.
_RING_MAX_SHIFT_NM = 20.0

# The NPC 8-fold template model is kept **local** to the particle-average plugin so
# it does not leak into the Convolution Segmentation geometry registry
# (`cs.GEOMETRY_MODELS`, which the conv dialogs enumerate). It needs no make_kernel —
# only its ParamSpecs (for the widgets) + `geometry_template_image("npc", …)`.
_NPC_TEMPLATE_PARAMS = (
    cs.ParamSpec("diameter_nm", "Diameter", 100.0, 10.0, 5000.0, 1.0, 1, " nm"),
    cs.ParamSpec("corner_nm", "Corner size", 12.0, 1.0, 500.0, 0.5, 1, " nm",
                 "Gaussian σ of each corner blob."),
    cs.ParamSpec("symmetry", "Symmetry (fold)", 8.0, 2.0, 16.0, 1.0, 0, "",
                 "Number of evenly-spaced corner blobs on the ring (NPC = 8)."),
)


def _template_model_spec(key: str):
    """(label, ParamSpec tuple) for a particle-average geometry template key."""
    if key == "npc":
        return "NPC ring (8-fold)", _NPC_TEMPLATE_PARAMS
    m = cs.GEOMETRY_MODELS[key]
    return m.label, m.params


def _overlap_snapshot(particles) -> list:
    """What the overlap check reads from each particle, captured on the UI
    thread so a later collect/remove cannot change a submitted run."""
    from copy import deepcopy
    from types import SimpleNamespace

    def ro(a):
        return None if a is None else readonly_array(np.asarray(a))

    keys = ("source_identity", "rezero_offset", "z_scaling_factor", "z_scale", "transform_4x4")
    return [SimpleNamespace(points=ro(p.points), tid=ro(p.tid), loc=ro(p.loc),
                            source_row=ro(p.source_row),
                            meta=deepcopy({k: p.meta[k] for k in keys if k in (p.meta or {})}))
            for p in particles]


def _digest(arr, dtype) -> str:
    """SHA-256 of an array's shape and its values as *dtype* (little-endian)."""
    import hashlib

    a = np.ascontiguousarray(np.asarray(arr), dtype=dtype)
    h = hashlib.sha256(repr(tuple(a.shape)).encode("ascii"))
    h.update(a.tobytes())
    return h.hexdigest()


def _observations(p) -> dict:
    """Which localizations of the source a particle holds: its source rows,
    identified by count, range and the SHA-256 of the sorted row numbers
    (int64, little-endian) -- or why that is unknown."""
    rows = getattr(p, "source_row", None)
    if rows is None:
        return {"available": False,
                "reason": "no source rows recorded (a particle set saved before row identity "
                          "was kept, or points without a source dataset)"}
    r = np.sort(np.asarray(rows, dtype=np.int64).ravel())
    return {"available": True, "n": int(r.size),
            "min": int(r[0]) if r.size else None, "max": int(r[-1]) if r.size else None,
            "sha256": _digest(r, "<i8"), "digest": "sorted int64 source rows"}


def _run_sources(particles) -> list:
    """Per-particle provenance: where each particle came from, which source
    localizations it holds (``observations``), the coordinate recipe that made
    its points (re-zero offset, Z scaling factor, Z scale, display transform;
    None = not recorded) and digests of the points and trace ids it brought.
    A dataset fingerprint alone identifies the acquisition, not the crop."""
    from copy import deepcopy

    out = []
    for p in particles:
        meta = p.meta or {}
        tf = meta.get("transform_4x4")
        out.append({
            "source": p.source, "roi": p.roi_name, "n_locs": p.n_locs,
            "source_identity": meta.get("source_identity") or None,
            "observations": _observations(p),
            "rezero_offset": meta.get("rezero_offset"),
            "z_scaling_factor": meta.get("z_scaling_factor"),
            "z_scaling_source": meta.get("z_scaling_source"),
            "source_num_dim": meta.get("source_num_dim"),
            "crop_box": meta.get("crop_box"),
            "z_scale": meta.get("z_scale"),
            "transform_4x4": None if tf is None else np.asarray(tf, float).reshape(4, 4),
            "source_version": meta.get("source_version"),
            "points_sha256": _digest(p.points, "<f8"),
            "tid_sha256": None if p.tid is None else _digest(p.tid, "<f8"),
        })
    # Freeze compound metadata on submission, just as the fitting buffers are
    # captured then. Later edits cannot change the recipe written by the worker.
    return deepcopy(out)


def _collection_warning(particles) -> str:
    unset = [p for p in particles if p.meta.get("source_num_dim") == 3
             and p.meta.get("z_scaling_source") == "default"]
    if not unset:
        return ""
    factors = sorted({float(p.meta["z_scaling_factor"]) for p in unset})
    values = ", ".join(str(v) for v in factors)
    return (f"{len(unset)} particles collected with Z scaling factor {values}, never set: "
            "axial sizes are apparent.")


def _fit_input(arrays, trace_grouping: bool) -> dict:
    """Digest of exactly what the fitter received (after any trace grouping)."""
    import hashlib

    h = hashlib.sha256()
    n = 0
    for a in arrays:
        A = np.asarray(a, float)
        n += int(A.shape[0]) if A.ndim else 0
        h.update(_digest(A, "<f8").encode("ascii"))
    return {"trace_grouping": bool(trace_grouping), "n_particles": len(arrays),
            "n_points": n, "sha256": h.hexdigest(),
            "digest": "SHA-256 over each particle's float64 fit-input digest, in order"}


def _image_job_bytes(payload_bytes: int, *, box_nm: float, pixel_nm: float, n_angles: int,
                     n_particles: int, peak_points: int) -> int:
    """Admission estimate (bytes) for an image-method job: its inputs and
    results (8× the input bytes), each concurrent worker's angle stack of canvas
    histograms/FFTs and rotated points, and one reference/canvas image."""
    from minflux_viewer.core.execution import CPU_THREADS

    grid = max(8, int(round(box_nm / max(pixel_nm, 1e-6))))
    canvas = grid + 2 * ((grid + 1) // 2)              # the finite-field canvas (pa._Field)
    workers = min(max(1, int(n_particles)), CPU_THREADS.per_lease)
    return int(8 * payload_bytes + workers * int(n_angles) * (64 * canvas**2 + 64 * peak_points)
               + 64 * canvas**2)


_TABLE_REJECT = "rejected in the fit table"
_TABLE_KEPT = "kept out by the fit table: "


def _table_reason(row: dict) -> str:
    """The reason a row the fit table shows as rejected stays out of a re-run:
    rejected there (by hand or the filter) when its run accepted it, else the
    run's own reason, carried forward (never stacked on repeated re-runs)."""
    q = str(row.get("qc") or "")
    if row.get("accepted") or not q:
        return _TABLE_REJECT
    return q if (q == _TABLE_REJECT or q.startswith(_TABLE_KEPT)) else _TABLE_KEPT + q


def _nothing_pooled_text(method: str, table: list, status: str | None) -> str:
    """Why a run pooled nothing, for the status line: the model fit's gates, or
    (image methods) the reasons in the QC column, and the way forward."""
    if method == "geomfit":
        return ("No particles passed the average / GoF gate. "
                "See the fit table; try widening bounds or lowering Min GoF.")
    if not table:
        return "No particle to average."
    if any(r.get("accepted") for r in table):
        return "No localizations were pooled; see the fit table."
    from collections import Counter

    def kind(r):
        q = str(r.get("qc") or "not accepted").split(":")[0]
        return "duplicate" if q.startswith("duplicate") else q

    why = ", ".join(f"{k} ({n})" for k, n in Counter(kind(r) for r in table).most_common())
    text = f"No particle entered the average: all {len(table)} were kept out — {why} (QC column)."
    if method in ("free", "npc_free") and status == pa.STOP_NONE_LEFT:
        text += " No reference could be learned, so no particle is aligned."
    return text + (" Accept particles by hand in the fit table and use 'Re-run with these "
                   "verdicts', or relax the checks and run again.")


def _merge_overlap(table: list, report: dict) -> None:
    """Add the overlap columns to a result table (rows parallel to particles)."""
    rows = report.get("rows") or []
    for i, row in enumerate(table):
        if i < len(rows):
            row.update(rows[i].as_table())


class _AverageSignals(BackgroundTaskSignals):
    progress = pyqtSignal(int, int)        # done, total


class _AverageTask(BackgroundTask):
    """Run an averaging closure off the UI thread, reporting progress + result."""

    signals: _AverageSignals

    def __init__(self, fn, *, description: str = "Particle average", resource_lease=None) -> None:
        def work(report):
            def progress(done, total):
                report(f"{int(done)}/{int(total)}")
                assert self._handle is not None
                self._handle.update(progress=int(done) / max(int(total), 1))
                self.signals.progress.emit(int(done), int(total))
            result = fn(progress)
            return np.asarray(result[0]), result[1], result[2] if len(result) > 2 else None

        super().__init__(work, description=description, category="analysis", resource_lease=resource_lease)
        self.signals = _AverageSignals()


class ParticleAverageWindow(QDialog):
    """Modeless particle-accumulator + averaging tool."""

    def __init__(self, state, dataset_idx: int | None = None, owner=None) -> None:
        super().__init__(None)
        self._state = state
        self._owner = owner
        self.setWindowTitle("Particle Average")
        self.resize(380, 820)
        self._particles: list[ParticleData] = []
        # Parallel to _particles: per-particle {channel_name: (M,3) re-zeroed points}
        # from the other overlay channels (multi-channel averaging).
        self._channels_by_particle: list[dict] = []
        self._channel_luts: dict[str, str] = {}
        self._ref_channel_name = ""
        self._template_spins: dict[str, QDoubleSpinBox] = {}
        self._task: _AverageTask | None = None   # running background task (keep a ref)
        self._last_pct = -1
        self._pending: dict = {}

        self._build_ui()
        self._refresh_rois()
        self._on_method_changed()
        self._on_tilt_axis_changed()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)

        # --- collect from active dataset -------------------------------------
        add_group = QGroupBox("Add particles from active dataset")
        av = QVBoxLayout(add_group)
        self._active_label = QLabel("")
        self._active_label.setStyleSheet("color:#888;")
        self._active_label.setWordWrap(True)
        av.addWidget(self._active_label)
        self._roi_list = QListWidget()
        self._roi_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._roi_list.setMaximumHeight(120)
        av.addWidget(self._roi_list)
        row = QHBoxLayout()
        refresh = QPushButton("Refresh")
        refresh.clicked.connect(self._refresh_rois)
        collect = QPushButton("Collect selected → particles")
        collect.clicked.connect(self._collect)
        row.addWidget(refresh)
        row.addWidget(collect, 1)
        av.addLayout(row)
        hint = QLabel("Select box ROIs (none = all), then Collect. Coordinates are "
                      "re-zeroed and stored as an independent copy.")
        hint.setStyleSheet("color:#888;")
        hint.setWordWrap(True)
        av.addWidget(hint)
        root.addWidget(add_group)

        # --- accumulated particles -------------------------------------------
        pool_group = QGroupBox("Collected particles (0)")
        self._pool_group = pool_group
        pv = QVBoxLayout(pool_group)
        self._pool_list = QListWidget()
        self._pool_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        pv.addWidget(self._pool_list, 1)
        prow = QHBoxLayout()
        rm = QPushButton("Remove selected")
        rm.clicked.connect(self._remove_selected)
        clr = QPushButton("Clear all")
        clr.clicked.connect(self._clear_particles)
        prow.addWidget(rm)
        prow.addWidget(clr)
        pv.addLayout(prow)
        prow2 = QHBoxLayout()
        save_btn = QPushButton("Save particles…")
        save_btn.clicked.connect(self._save_particles)
        load_btn = QPushButton("Load…")
        load_btn.clicked.connect(self._load_particles)
        prow2.addWidget(save_btn)
        prow2.addWidget(load_btn)
        pv.addLayout(prow2)
        root.addWidget(pool_group, 1)

        # --- average method ---------------------------------------------------
        method_group = QGroupBox("Average method")
        mv = QVBoxLayout(method_group)
        self._method = QComboBox()
        self._method.addItem("Template-free (reference-free)", "free")
        self._method.addItem("Template-provided (geometry)", "template")
        self._method.addItem("NPC-assisted reference averaging (8-fold)", "npc_free")
        self._method.addItem("NPC two-ring model fit (3-D, 8-fold)", "geomfit")
        self._method.setItemData(0, (
            "Learns the reference from the particles themselves, with equal weight per "
            "particle and no symmetry. With sparse labelling it can gather the "
            "brightest corners into one sector, even when every corner is labelled "
            "equally often on average. For NPCs use the model fit, the NPC template, "
            "or the NPC-assisted reference averaging."), Qt.ItemDataRole.ToolTipRole)
        self._method.setItemData(2, (
            "Template-free averaging whose reference is made 8-fold symmetric at every "
            "update: an explicit NPC assumption, not a generic reconstruction. Each "
            "particle is still pooled once. Selecting it turns on the NPC double-ring "
            "axial correction."), Qt.ItemDataRole.ToolTipRole)
        self._method.currentIndexChanged.connect(self._on_method_changed)
        mv.addWidget(self._method)

        # template geometry sub-params
        self._template_box = QWidget()
        tb = QFormLayout(self._template_box)
        tb.setContentsMargins(12, 0, 0, 0)
        self._geom_combo = QComboBox()
        for key in _TEMPLATE_MODELS:
            self._geom_combo.addItem(_template_model_spec(key)[0], key)
        # Connect AFTER populating so the initial addItem does not fire the handler
        # before _tilt_correct exists.
        self._geom_combo.currentIndexChanged.connect(self._on_geom_changed)
        tb.addRow("Geometry:", self._geom_combo)
        self._template_param_form = QFormLayout()
        tb.addRow(self._template_param_form)
        mv.addWidget(self._template_box)

        # image-method params (template-free / template-provided)
        self._image_box = QWidget()
        ib = QFormLayout(self._image_box)
        ib.setContentsMargins(12, 0, 0, 0)
        self._box_size = self._dspin(8.0, 5000.0, 150.0, 0, 5.0, " nm")
        self._pixel = self._dspin(0.5, 50.0, 3.0, 1, 0.5, " nm")
        self._angles = QSpinBox(); self._angles.setRange(4, 360); self._angles.setValue(36)
        self._iters = QSpinBox(); self._iters.setRange(1, 100); self._iters.setValue(30)
        self._iters.setToolTip(
            "Maximum align→average iterations (template-free), a safety cap. Iteration "
            "normally stops earlier when the alignment score converges — see "
            "Convergence tol.")
        self._conv_tol = self._dspin(0.0, 0.1, 0.0001, 5, 0.0001, "")
        self._conv_tol.setToolTip(
            "Early-stop tolerance (template-free): stop when the relative improvement in "
            "the mean alignment score between iterations falls below this — the EM/MLE "
            "convergence rule (cf. scikit-learn GaussianMixture(tol=…)). 0 disables early "
            "stop (always run Max iterations).")
        self._tilt_correct = QCheckBox("Correct axial tilt (3-D, per particle)")
        self._tilt_correct.setToolTip(
            "Untilt each particle about the axis chosen below before the 2-D "
            "alignment, so tilted 3-D particles average correctly. No-op for 2-D data.")
        self._tilt_axis = QComboBox()
        self._tilt_axis.addItem("Plane normal (PCA)", "plane")
        self._tilt_axis.addItem("NPC double ring (axis + midplane)", "ring")
        self._tilt_axis.setToolTip(
            "Plane normal (PCA): the smallest-variance direction, right for flat "
            "particles. For two rings further apart than about 0.7 × their diameter "
            "it lies in the ring plane and turns the particle on its side.\n"
            "NPC double ring: two parallel circles on a shared axis, the axis searched "
            "up to Ring tilt max. Each particle is centred on its ring centre and "
            "midplane, not its centroid, which a ring with more labelled sites pulls.")
        self._tilt_axis.currentIndexChanged.connect(self._on_tilt_axis_changed)
        self._ring_box = QWidget()
        rb = QFormLayout(self._ring_box)
        rb.setContentsMargins(0, 0, 0, 0)
        self._ring_tilt_max = self._dspin(0.0, 90.0, _RING_TILT_MAX_DEG, 0, 1.0, "°")
        self._ring_tilt_max.setToolTip(
            "Largest axis tilt searched. 0 keeps every axis on +Z (flat pores, as for "
            "a nuclear envelope lying on the coverslip).")
        self._ring_inter_min = self._dspin(0.0, 200.0, _RING_INTER_MIN_NM, 1, 1.0, " nm")
        self._ring_inter_min.setToolTip(
            "Smallest ring separation the axis search accepts, at the data's axial "
            "scale. With 0 a tilted single ring is an allowed answer, and with only a "
            "few labelled corners it can fit as well as two flat rings whose corners "
            "are split between them.")
        self._ring_max_shift = self._dspin(0.0, 500.0, _RING_MAX_SHIFT_NM, 1, 1.0, " nm")
        self._ring_max_shift.setSpecialValueText("no limit")
        self._ring_max_shift.setToolTip(
            "Largest XY shift the alignment may apply to a particle whose ring "
            "centre was found (0 = no limit). The ring preparation already centres "
            "each pore, so a larger shift means the match is elsewhere; a shift that "
            "ends on this limit is reported in the table's 'At limit' column.")
        rb.addRow("Ring tilt max:", self._ring_tilt_max)
        rb.addRow("Ring separation min:", self._ring_inter_min)
        rb.addRow("Max shift from ring centre:", self._ring_max_shift)
        self._second_limit = QCheckBox("Second pass without shifts at the limit")
        self._second_limit.setToolTip(
            "Off by default. Run the average a second time without the particles whose "
            "shift ended on the limit above, so they shape no reference. On sparse, "
            "background-heavy data many good pores end there, so 'At limit' alone is a "
            "weak rejection signal. Both passes are recorded with the result.")
        rb.addRow("", self._second_limit)
        self._multichannel = QCheckBox("Combine overlay channels (apply transform)")
        self._multichannel.setToolTip(
            "When the active dataset is one channel of an overlay: align/average using "
            "this (reference) channel and apply each particle's transform to the other "
            "channel(s) too, producing a combined multi-channel averaged overlay. "
            "Default on for an overlay; only the reference channel is used to align.")
        self._multichannel.clicked.connect(lambda *_: setattr(self, "_multichannel_user_set", True))
        self._image_group = self._trace_group_checkbox()
        self._second_outliers = QCheckBox("Second pass without score outliers")
        self._second_outliers.setToolTip(
            "Off by default. Every run flags 'score outliers': accepted particles whose "
            "score against a reference without themselves (the LOO score) lies more than "
            "3 robust standard deviations below the median. With this on, the average "
            "is run a second time without them, so they shape no reference. A re-run "
            "with a fit table's verdicts never leaves out a particle the table accepts. "
            "Both passes are recorded with the result.\n"
            "The flag needs a stable reference: it is reliable with a template and with "
            "the NPC-assisted method. With generic template-free averaging on a small, "
            "sparse set the learned reference itself is unstable and the flag is not "
            "reliable. A diffuse cloud is rarely flagged: its smooth image still matches "
            "a blurred reference.")
        ib.addRow("Average box:", self._box_size)
        ib.addRow("Pixel size:", self._pixel)
        ib.addRow("Rotation steps:", self._angles)
        ib.addRow("Max iterations:", self._iters)
        ib.addRow("Convergence tol:", self._conv_tol)
        ib.addRow("", self._tilt_correct)
        ib.addRow("Tilt axis:", self._tilt_axis)
        ib.addRow(self._ring_box)
        ib.addRow("", self._image_group)
        ib.addRow("", self._second_outliers)
        self._subpixel = QCheckBox("Sub-pixel refinement")
        self._subpixel.setChecked(False)            # follows the method; see _on_method_changed
        self._subpixel.setToolTip(
            "Refine each particle's alignment below one pixel and one rotation step "
            "(parabolic around the best grid answer), score the refined transform exactly, "
            "and keep it only when that score is higher. On by default for the template "
            "method, where on simulated pores it cut the per-particle centre error by "
            "15-27 %; off by default for the learned methods (2-18 % with the NPC-assisted "
            "method). The average itself barely changed; runs take 5-20 % longer. A choice "
            "made here by hand is kept when the method changes; the run record says which "
            "was used.")
        self._subpixel.clicked.connect(lambda *_: setattr(self, "_subpixel_user_set", True))
        ib.addRow("", self._subpixel)
        mv.addWidget(self._image_box)

        # NPC geometry model-fit params (unbiased canonical two-ring fit)
        self._geomfit_box = QWidget()
        gb = QFormLayout(self._geomfit_box)
        gb.setContentsMargins(12, 0, 0, 0)
        self._g_diam_min = self._dspin(20.0, 300.0, 60.0, 1, 1.0, " nm")
        self._g_diam_max = self._dspin(20.0, 400.0, 130.0, 1, 1.0, " nm")
        self._g_inter_min = self._dspin(0.0, 150.0, DEFAULT_INTER_BOUNDS[0], 1, 1.0, " nm")
        self._g_inter_min.setToolTip(
            "Smallest inter-ring separation, at the data's axial scale. Above 0 it "
            "asserts two rings; 0 also allows a single, possibly tilted ring, which "
            "sparse labelling can fit about as well as two flat rings.")
        self._g_inter_max = self._dspin(0.0, 200.0, DEFAULT_INTER_BOUNDS[1], 1, 1.0, " nm")
        self._g_inter_max.setToolTip(
            "Largest inter-ring separation, at the data's axial scale. An uncorrected "
            "Z scaling factor makes the apparent separation larger than the physical "
            "one; fits pinned here are flagged in the table's At bound column.")
        self._g_rim_min = self._dspin(0.5, 60.0, 1.0, 1, 0.5, " nm")
        self._g_rim_max = self._dspin(0.5, 80.0, 30.0, 1, 0.5, " nm")
        self._g_tilt_max = self._dspin(0.0, 90.0, 45.0, 0, 1.0, "°")
        self._g_sym = QSpinBox(); self._g_sym.setRange(2, 16); self._g_sym.setValue(8)
        self._g_max_iter = QSpinBox()
        self._g_max_iter.setRange(1, 100000)
        self._g_max_iter.setValue(1500)
        self._g_max_iter.setToolTip("Optimizer iteration limit (at most twice as many objective evaluations). "
                                   "Only converged, finite fits enter an average. Increase this limit to retry exhausted fits.")
        self._g_min_gof = self._dspin(-1.0, 1.0, 0.3, 2, 0.05, "")
        self._g_min_gof.setToolTip(
            "Goodness-of-fit gate (R² of point-to-nearest-corner residuals): only "
            "particles whose canonical NPC fit reaches this are pooled. Every fitted "
            "particle is still listed in the table for parameter study / re-filtering.")
        self._geom_group = self._trace_group_checkbox()
        self._geom_subunit_init = QCheckBox("Seed fit from LoG sub-units (init only)")
        self._geom_subunit_init.setChecked(True)
        self._geom_subunit_init.setToolTip(
            "Seed each fit's radius / phase / inter-ring from LoG-detected sub-units "
            "(the corners). Initialization only: the fit still runs on the "
            "localizations, but a local optimizer can end in a different optimum "
            "from a different start, so the seed can change the result. Without "
            "trace ids there are no sub-units, and the double-ring fit is the seed.")
        for lbl, w in (("Diameter min:", self._g_diam_min), ("Diameter max:", self._g_diam_max),
                       ("Inter-ring min:", self._g_inter_min), ("Inter-ring max:", self._g_inter_max),
                       ("Rim min:", self._g_rim_min), ("Rim max:", self._g_rim_max),
                       ("Tilt max:", self._g_tilt_max), ("Symmetry:", self._g_sym),
                       ("Optimizer iterations:", self._g_max_iter),
                       ("Min goodness of fit:", self._g_min_gof)):
            gb.addRow(lbl, w)
        gb.addRow("", self._geom_group)
        gb.addRow("", self._geom_subunit_init)
        self._geom_compare = QCheckBox("Compare models (one ring; fold − 1 / + 1) — about 4× slower")
        self._geom_compare.setToolTip(
            "Off by default. Refit every accepted particle as one ring (inter-ring distance "
            "fixed at 0) and as two rings at one fold fewer and one more, to the same data "
            "with the same likelihood, and compare AICc with the two-ring fit (the table's "
            "ΔAICc columns: positive favours the two-ring fit). 'Not decisive' when the "
            "best model leads by less than 2; 'incomplete' when an alternative fit did not "
            "converge (never decisive, since the missing model might have won). The run "
            "summary counts crops, not independent pores. A report only: acceptance does "
            "not change.")
        gb.addRow("", self._geom_compare)
        info = QLabel("Fits a canonical 8-corner two-ring NPC to each particle's 3-D "
                      "points, starting from the fitted double-ring axis and from +Z; "
                      "the better likelihood wins. Inter-ring min = 0 also allows a "
                      "single (possibly tilted) ring. A fit pinned at a bound is flagged "
                      "in the table: check the Z scaling factor before widening bounds.")
        info.setStyleSheet("color:#888;"); info.setWordWrap(True)
        gb.addRow(info)
        mv.addWidget(self._geomfit_box)
        # Shared across methods (template-free / template-provided / NPC two-ring):
        # combine the overlay's other channels by replaying each particle's transform.
        mv.addWidget(self._multichannel)
        root.addWidget(method_group)

        self._status = QLabel("")
        self._status.setStyleSheet("color:#1a8;")
        self._status.setWordWrap(True)
        root.addWidget(self._status)

        btns = QHBoxLayout()
        self._run_btn = QPushButton("Run Average")
        self._run_btn.clicked.connect(self._run)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.close)
        btns.addWidget(self._run_btn)
        btns.addWidget(close_btn)
        root.addLayout(btns)

        self._rebuild_template_params()

    @staticmethod
    def _trace_group_checkbox() -> QCheckBox:
        """A 'use trace grouping' checkbox (default on): collapse each MINFLUX
        trace (tid) to one centroid per molecule-blink before averaging."""
        chk = QCheckBox("Use trace grouping (collapse tid → 1 point/molecule)")
        chk.setChecked(True)
        chk.setToolTip(
            "Collapse each MINFLUX trace (tid = one emitter's on-event) to its centroid "
            "before fitting/aligning — one equal vote per molecule-blink instead of one "
            "per (correlated) localization. De-biases long/bright molecules, denoises and "
            "speeds the fit. Uncheck to use every raw localization.")
        return chk

    @staticmethod
    def _dspin(lo, hi, val, decimals, step, suffix) -> QDoubleSpinBox:
        s = QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setDecimals(decimals)
        s.setSingleStep(step)
        s.setValue(val)
        if suffix:
            s.setSuffix(suffix)
        return s

    def _on_method_changed(self) -> None:
        m = self._method.currentData()
        self._template_box.setVisible(m == "template")
        self._image_box.setVisible(m in _IMAGE_METHODS)
        self._geomfit_box.setVisible(m == "geomfit")
        if hasattr(self, "_subpixel") and not getattr(self, "_subpixel_user_set", False):
            self._subpixel.setChecked(m == "template")      # D16: on for the template only
        if m == "npc_free" and hasattr(self, "_tilt_correct"):
            # The NPC assumption comes with the NPC double-ring preparation (and its
            # checks); still user-changeable.
            self._tilt_correct.setChecked(True)
            self._tilt_axis.setCurrentIndex(self._tilt_axis.findData("ring"))

    def _on_geom_changed(self) -> None:
        self._rebuild_template_params()
        # The NPC ring model targets a 3-D double ring, so bundle the double-ring
        # axial correction with it (still user-changeable). PCA would turn a pore
        # whose rings are far apart on its side.
        if self._geom_combo.currentData() == "npc" and hasattr(self, "_tilt_correct"):
            self._tilt_correct.setChecked(True)
            self._tilt_axis.setCurrentIndex(self._tilt_axis.findData("ring"))

    def _on_tilt_axis_changed(self) -> None:
        self._ring_box.setVisible(self._tilt_axis.currentData() == "ring")

    def _rebuild_template_params(self) -> None:
        while self._template_param_form.rowCount():
            self._template_param_form.removeRow(0)
        self._template_spins.clear()
        _label, params = _template_model_spec(self._geom_combo.currentData())
        for ps in params:
            spin = self._dspin(ps.lo, ps.hi, ps.default, ps.decimals, ps.step, ps.suffix)
            self._template_param_form.addRow(ps.label + ":", spin)
            self._template_spins[ps.name] = spin

    # ----------------------------------------------------------- active dataset
    def _active_idx(self):
        idx = self._state.active_idx
        return idx if idx is not None and 0 <= idx < len(self._state.datasets) else None

    def _active_dataset(self):
        idx = self._active_idx()
        return self._state.datasets[idx] if idx is not None else None

    def _overlay_members(self) -> list:
        """The active dataset's overlay channels ``[(name, ds, lut), …]`` (reference
        first), or ``[]`` when it is not part of a multi-channel overlay."""
        from minflux_viewer.core.overlay import dataset_group_id, overlay_members
        idx = self._active_idx()
        if idx is None:
            return []
        active = self._state.datasets[idx]
        if not dataset_group_id(active):
            return []
        members = overlay_members(self._state, idx)
        if len(members) < 2:
            return []
        out = []
        for i, ds in members:
            lut = ds.state.get("render_channel_lut") or ds.state.get("overlay_lut") or ""
            out.append((ds.name, ds, str(lut)))
        # reference (active) channel first
        out.sort(key=lambda t: 0 if t[1] is active else 1)
        return out

    def _should_collect_multichannel(self) -> bool:
        """At collect time: pull the other overlay channels too?"""
        return (self._multichannel.isEnabled() and self._multichannel.isChecked()
                and len(self._overlay_members()) >= 2)

    def _multichannel_active(self) -> bool:
        """At run time: do we have collected channel data + a compatible method?"""
        return (self._method.currentData() in (*_IMAGE_METHODS, "geomfit")
                and self._multichannel.isChecked() and len(self._channel_luts) >= 2)

    def _multichannel_data(self) -> dict:
        """Per-channel per-particle points (parallel to ``_particles``) + luts, for
        the worker to replay the reference transform onto the other channels."""
        if not self._multichannel_active():
            return {"channels": {}, "ref_name": "", "luts": {}, "ref_lut": ""}
        n = len(self._particles)
        others = [name for name in self._channel_luts if name != self._ref_channel_name]
        channels = {
            name: [(readonly_array(self._channels_by_particle[i][name])
                    if i < len(self._channels_by_particle) and name in self._channels_by_particle[i] else None)
                   for i in range(n)]
            for name in others}
        return {"channels": channels, "ref_name": self._ref_channel_name,
                "luts": dict(self._channel_luts),
                "ref_lut": self._channel_luts.get(self._ref_channel_name, "")}

    def _box_records(self) -> list:
        """Rectangle ROIs available for particle extraction.

        The ROI store is global, and detection boxes are commonly generated on a
        **processed copy** of the data — e.g. an aggregated + ring-convolved copy
        used only to find particles — and then applied to the source dataset (or,
        as is typical, to a DCR-separated channel of it), which has a *different*
        ``dataset_idx``. So we do NOT scope to the active dataset's index: every
        rectangle ROI is offered, and extraction is coordinate-based against
        whatever the active dataset is (a box that doesn't overlap it simply
        yields no particle). Previously the ``dataset_idx == active`` filter here
        silently hid detection boxes made on a processed copy, so the particle
        list came up empty.
        """
        return [r for r in self._state.rois.records if r.type == "rectangle"]

    def _refresh_rois(self) -> None:
        ds = self._active_dataset()
        members = self._overlay_members()
        if ds and members:
            names = ", ".join(n for n, _d, _l in members)
            self._active_label.setText(
                f"Active: <b>{ds.name}</b> — overlay of {len(members)} channels ({names})")
        else:
            self._active_label.setText(
                f"Active: <b>{ds.name}</b>" if ds else "No active dataset.")
        # Multi-channel is available (and on by default) only for an overlay.
        in_overlay = bool(members)
        self._multichannel.setEnabled(in_overlay)
        if in_overlay and not getattr(self, "_multichannel_user_set", False):
            self._multichannel.setChecked(True)
        elif not in_overlay:
            self._multichannel.setChecked(False)
        self._roi_list.clear()
        for rec in self._box_records():
            b = rectangle_bounds(rec)
            side = max(b[1] - b[0], b[3] - b[2]) if b else 0.0
            item = QListWidgetItem(f"{rec.name}   {side:.0f} nm")
            item.setData(Qt.ItemDataRole.UserRole, rec.id)
            self._roi_list.addItem(item)

    def _selected_records(self) -> list:
        ids = {it.data(Qt.ItemDataRole.UserRole) for it in self._roi_list.selectedItems()}
        recs = self._box_records()
        chosen = [r for r in recs if r.id in ids]
        return chosen if chosen else recs

    # ----------------------------------------------------------- collection
    def _collect(self) -> None:
        ds = self._active_dataset()
        if ds is None:
            self._status.setText("No active dataset to collect from.")
            return
        records = self._selected_records()
        try:
            if self._should_collect_multichannel():
                added = self._collect_multichannel(ds, records)
                extra = f" + {len(self._channel_luts) - 1} overlay channel(s)"
            else:
                new = extract_particles(ds, records)
                self._particles.extend(new)
                self._channels_by_particle.extend({} for _ in new)
                added = len(new)
                extra = ""
        except Exception as exc:
            self._status.setText(f"Collect failed: {exc}")
            return
        self._populate_pool()
        self._status.setText(
            f"Collected {added} particle(s) from '{ds.name}'{extra} "
            f"(total {len(self._particles)}).")

        warning = _collection_warning(self._particles[-added:] if added else [])
        if warning:
            self._status.setText(self._status.text() + " " + warning)
            self._state.log(warning)

    def _collect_multichannel(self, ds, records) -> int:
        """Collect the reference particle **and** the co-located points from every
        other overlay channel (re-zeroed by the reference offset) per ROI."""
        from minflux_viewer.core.particle_extract import channel_points_in_roi
        members = self._overlay_members()
        self._ref_channel_name = ds.name
        self._channel_luts = {name: lut for name, _d, lut in members}
        others = [(name, d) for name, d, _l in members if d is not ds]
        added = 0
        ident = source_identity(ds)                 # once, not once per ROI
        for rec in records:
            ps = extract_particles(ds, [rec], identity=ident)
            if not ps:
                continue
            p = ps[0]
            offset = p.meta.get("rezero_offset", [0.0, 0.0, 0.0])
            chans: dict = {}
            for name, other in others:
                pts = channel_points_in_roi(other, rec, offset)
                if pts.shape[0] >= 1:
                    chans[name] = pts
            self._particles.append(p)
            self._channels_by_particle.append(chans)
            added += 1
        return added

    def _populate_pool(self) -> None:
        self._pool_list.clear()
        for i, p in enumerate(self._particles):
            tag = "tid" if p.tid is not None else "no-tid"
            if p.unit_id is not None and p.unit_id.max() > 0:
                tag += f", {int(p.unit_id.max())}u"
            nch = len(self._channels_by_particle[i]) if i < len(self._channels_by_particle) else 0
            if nch:
                tag += f", +{nch}ch"
            self._pool_list.addItem(QListWidgetItem(
                f"{p.source} · {p.roi_name} · {p.n_locs} locs ({tag})"))
        self._pool_group.setTitle(f"Collected particles ({len(self._particles)})")

    def _remove_selected(self) -> None:
        rows = sorted((self._pool_list.row(it) for it in self._pool_list.selectedItems()),
                      reverse=True)
        for r in rows:
            if 0 <= r < len(self._particles):
                del self._particles[r]
                if r < len(self._channels_by_particle):
                    del self._channels_by_particle[r]
        self._populate_pool()

    def _clear_particles(self) -> None:
        self._particles.clear()
        self._channels_by_particle.clear()
        self._channel_luts = {}
        self._populate_pool()

    # ----------------------------------------------------------- save / load
    def _save_particles(self) -> None:
        if not self._particles:
            self._status.setText("Collect or load at least one particle first.")
            return
        opts = ParticleSaveDialog(self).get_options()
        if opts is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save particle set", "particles.h5",
            "MINFLUX particle set (*.h5);;All files (*)")
        if not path:
            return
        if not path.lower().endswith((".h5", ".hdf5")):
            path += ".h5"
        try:
            save_particle_set(path, self._particles,
                              content=opts["content"], include_raw_loc=opts["include_raw_loc"])
        except Exception as exc:
            self._status.setText(f"Save failed: {exc}")
            self._state.log(f"Particle set save failed: {exc}", "ERROR")
            return
        n_attr = len({k for p in self._particles for k in (p.attrs or {})}) \
            if opts["content"] == "all" else 0
        self._state.log(
            f"Saved {len(self._particles)} particle(s) to '{Path(path).name}' "
            f"(content={opts['content']}, raw loc={'yes' if opts['include_raw_loc'] else 'no'}, "
            f"{n_attr} attribute column(s)).")
        self._status.setText(f"Saved {len(self._particles)} particle(s) → {Path(path).name}")

    def _load_particles(self) -> None:
        spec = ParticleLoadDialog(self).get_spec()
        if spec is None:
            return
        loaded: list = []
        errors: list[str] = []
        if spec["mode"] == "particle_set":
            paths = spec["paths"]
            # Pool every file; a bad file is skipped (logged) so one failure
            # doesn't abort the whole batch.
            for p in paths:
                try:
                    loaded.extend(load_particle_set(p))
                except Exception as exc:
                    errors.append(f"{Path(p).name}: {exc}")
                    self._state.log(f"Particle load failed ({Path(p).name}): {exc}", "ERROR")
            src = Path(paths[0]).name if len(paths) == 1 else f"{len(paths)} particle-set files"
        else:
            try:
                ds = self._load_pair_dataset(spec["data_path"])
                if ds is None:
                    return                                   # MSR dataset choice cancelled
                records = records_from_roi_json(spec["roi_path"])
                loaded = extract_particles(ds, records)
                src = f"{Path(spec['data_path']).name} + {Path(spec['roi_path']).name}"
            except Exception as exc:
                self._status.setText(f"Load failed: {exc}")
                self._state.log(f"Particle load failed: {exc}", "ERROR")
                return
        if not loaded:
            if errors:
                self._status.setText(f"Load failed: {errors[0]}"
                                     + (f" (+{len(errors) - 1} more)" if len(errors) > 1 else ""))
            else:
                self._status.setText("No particles found in the selection (no box ROIs / too few locs?).")
            return
        self._particles.extend(loaded)
        self._channels_by_particle.extend({} for _ in loaded)   # loaded particles: single channel
        self._populate_pool()
        msg = (f"Loaded {len(loaded)} particle(s) from {src} "
               f"(total {len(self._particles)}).")
        if errors:
            msg += f"  {len(errors)} file(s) failed."
        warning = _collection_warning(loaded)
        if warning:
            msg += " " + warning
        self._state.log(msg)
        self._status.setText(msg)

    def _load_pair_dataset(self, path):
        """The dataset of a data + ROI pair, read off-viewer.

        ``.msr`` goes through the canonical MSR open path
        (:func:`msr.quick_open.load_viewer_msr`); a file with several MINFLUX
        datasets asks which one the ROIs belong to (None when cancelled).
        Coordinates and the Z scaling factor are taken as that reader leaves
        them, as for the other formats: the asynchronous post-load estimate of
        the main window is not applied, and the factor used is recorded with
        each particle."""
        if Path(path).suffix.lower() != ".msr":
            return load_any_dataset(path, prefs=self._state.prefs)
        from minflux_viewer.msr.quick_open import load_viewer_msr

        datasets = load_viewer_msr(path, prefs=self._state.prefs)
        if not datasets:
            raise ValueError(f"'{Path(path).name}' contains no MINFLUX dataset.")
        if len(datasets) == 1:
            return datasets[0]
        return self._choose_msr_dataset(path, datasets)

    def _choose_msr_dataset(self, path, datasets):
        """Ask which dataset of a multi-dataset ``.msr`` to crop (None: cancelled)."""
        from PyQt6.QtWidgets import QInputDialog

        names = [f"{i + 1}: {getattr(d, 'name', '')}" for i, d in enumerate(datasets)]
        choice, ok = QInputDialog.getItem(
            self, "Choose dataset",
            f"'{Path(path).name}' holds {len(datasets)} MINFLUX datasets. "
            "Which one do the ROIs belong to?", names, 0, False)
        if not ok:
            return None
        return datasets[names.index(choice)]

    # ----------------------------------------------------------- run
    def _grouped_points(self, use_grouping: bool) -> list:
        """Per-particle point arrays for a fit, optionally collapsed to trace
        (tid) centroids — one point per molecule-blink (de-biasing over-counting)."""
        if not use_grouping:
            return [readonly_array(np.asarray(p.points, float)) for p in self._particles]
        return [pa.collapse_traces(p.points, p.tid) for p in self._particles]

    def _use_grouping_for(self, method: str) -> bool:
        if method in _IMAGE_METHODS:
            return bool(self._image_group.isChecked())
        if method == "geomfit":
            return bool(self._geom_group.isChecked())
        return False

    def _run(self) -> None:
        self._start_run(None)

    def _start_run(self, verdicts: dict | None = None) -> None:
        """Start an averaging run. *verdicts* (image methods only) re-runs with a
        fit table's whole Accepted column (:meth:`_rerun_with_verdicts`):
        ``{"accept": [i, ...], "reject": {i: reason}, "from_run": run_id}``,
        0-based. Accepted particles take part even where an NPC check would keep
        them out; rejected ones stay out with their reason."""
        if self._task is not None:
            return                                           # already averaging
        if not self._particles:
            self._status.setText("Collect at least one particle first.")
            return
        if self._owner is None or not hasattr(self._owner, "add_particle_average_dataset"):
            return
        method = self._method.currentData()
        if verdicts is not None and method not in _IMAGE_METHODS:
            return
        n_in = len(self._particles)
        use_grouping = self._use_grouping_for(method)
        from minflux_viewer.core.job_resources import JOB_RESOURCES, ResourceAdmissionError

        # Include concurrent angle-stack histograms/FFTs and rotated points.
        payload_bytes = sum(np.asarray(p.points).nbytes + (
            0 if p.tid is None else np.asarray(p.tid).nbytes) for p in self._particles)
        if self._multichannel_active():
            payload_bytes += sum(np.asarray(points).nbytes
                                 for channels in self._channels_by_particle
                                 for points in channels.values() if points is not None)
        if method == "geomfit":
            estimate = 8 * payload_bytes + 8 * 1024**2
        else:
            estimate = _image_job_bytes(
                payload_bytes, box_nm=self._box_size.value(), pixel_nm=self._pixel.value(),
                n_angles=int(self._angles.value()), n_particles=n_in,
                peak_points=max((len(p.points) for p in self._particles), default=0))
        try:
            lease = JOB_RESOURCES.acquire(estimate)
        except ResourceAdmissionError as exc:
            self._status.setText(str(exc))
            return
        # Admission precedes grouping/copying, and includes raw fit-init and
        # secondary-channel inputs even when grouping collapses the reference.
        grouped = self._grouped_points(use_grouping)
        ov_snapshot = _overlap_snapshot(self._particles)
        sources = _run_sources(self._particles)
        crop_boxes = [None if p.meta.get("crop_box") is None else dict(p.meta["crop_box"])
                      for p in self._particles]
        import uuid

        run_id = uuid.uuid4().hex                  # ties a table, its re-runs and their records
        v_reject = {int(i): str(why) for i, why in dict((verdicts or {}).get("reject") or {}).items()}
        v_accept = sorted(int(i) for i in (verdicts or {}).get("accept", ()))

        def _excluded(report: dict) -> dict:
            """The overlap check's exclusions (they win) and the table's rejections."""
            return {**v_reject, **report["exclude"]}

        def _verdict_record(table: list) -> dict:
            """What the table asked for, and what the run made of it."""
            asked = set(v_accept)
            return {"from_run": (verdicts or {}).get("from_run"),
                    "accepted": [i + 1 for i in v_accept],
                    "kept_out": {str(i + 1): why for i, why in sorted(v_reject.items())},
                    "npc_check_waived": [i + 1 for i, r in enumerate(table)
                                         if i in asked and "NPC check waived" in str(r.get("flags"))],
                    "accepted_but_kept_out": {str(i + 1): r.get("qc", "") for i, r in enumerate(table)
                                              if i in asked and not r.get("accepted")}}

        def _provenance(settings: dict, report: dict, desc: str, table: list) -> dict:
            """Run record: settings, sources, overlap outcome, the run summary and
            (model fit) the population statistics (worker thread)."""
            import datetime
            run_settings = {**settings, "trace_grouping": use_grouping}
            if verdicts is not None:
                run_settings["table_verdicts"] = _verdict_record(table)
            prov = pa.run_provenance(method, run_settings, sources)
            prov["run_id"] = run_id
            prov["fit_input"] = pa.json_ready(_fit_input(grouped, use_grouping))
            prov["overlap"] = {"counts": report.get("counts", {}),
                               "n_groups": report.get("n_groups", 0),
                               "excluded": {str(k + 1): v for k, v in report["exclude"].items()}}
            prov["result"] = desc
            for row, source in zip(table, sources):
                row["z_scaling_source"] = source["z_scaling_source"]
                row["source_num_dim"] = source["source_num_dim"]
            summary = pstats.run_summary(table)
            prov["run_summary"] = summary["counts"]
            text = summary["text"]
            if method == "geomfit":
                population = pstats.population_summary(table)
                prov["population"] = pa.json_ready(population)
                text += "\n" + pstats.describe_population(population)
            prov["summary_text"] = text
            prov["finished_utc"] = datetime.datetime.now(
                datetime.timezone.utc).isoformat(timespec="seconds")
            return prov

        def _with_overlap(desc: str, report: dict) -> str:
            line = po.describe(report)
            return f"{desc}; {line}" if line else desc

        # Read every widget value on the UI thread, then build a closure that does
        # the heavy work off-thread (never touch widgets from the worker).
        if method == "geomfit":
            g_particles = grouped
            dbounds = (self._g_diam_min.value(), self._g_diam_max.value())
            ibounds = (self._g_inter_min.value(), self._g_inter_max.value())
            rbounds = (self._g_rim_min.value(), self._g_rim_max.value())
            tmax = float(self._g_tilt_max.value())
            gsym = int(self._g_sym.value())
            gmingof = float(self._g_min_gof.value())
            gmaxiter = int(self._g_max_iter.value())
            # Raw localizations + trace ids for the LoG sub-unit fit-init (the fit
            # itself uses g_particles, which may be trace-collapsed).
            g_subinit = bool(self._geom_subunit_init.isChecked())
            g_init_pts = [readonly_array(np.asarray(p.points, float)) for p in self._particles]
            g_init_tids = [(None if p.tid is None else readonly_array(p.tid)) for p in self._particles]
            # Multi-channel: capture the other channels' per-particle points (UI
            # thread) so the worker can replay the reference particle's fitted
            # transform onto them (same as template-free / template-provided).
            mc = self._multichannel_data()

            g_settings = dict(diameter_bounds=dbounds, inter_bounds=ibounds, rim_bounds=rbounds,
                              tilt_max_deg=tmax, symmetry=gsym, min_gof=gmingof,
                              max_iter=gmaxiter, max_fev=2 * gmaxiter, subunit_init=g_subinit,
                              model_comparison=bool(self._geom_compare.isChecked()))

            def compute(progress):
                from minflux_viewer.analysis import npc_geomfit as gfit
                report = po.source_overlap(ov_snapshot)
                res = gfit.average_npc_geomfit(
                    g_particles, init_particles=g_init_pts, init_tids=g_init_tids,
                    exclude=report["exclude"], progress=progress, crop_boxes=crop_boxes, **g_settings)
                _merge_overlap(res["table"], report)
                diams = [r["diameter"] for r in res["table"] if np.isfinite(r.get("diameter", np.nan))]
                med = float(np.median(diams)) if diams else float("nan")
                n_bound = sum(1 for r in res["table"] if r.get("accepted") and r.get("at_bound"))
                desc = (f"NPC model fit: {res['n_accepted']}/{res['n_particles']} accepted "
                        f"(converged, GoF≥{gmingof:g}, maxiter={gmaxiter}), median diameter {med:.1f} nm")
                if n_bound:
                    desc += (f"; {n_bound} accepted fit(s) end on a parameter bound "
                             "(At bound column)")
                n_amb = sum(1 for r in res["table"] if r.get("accepted") and r.get("ambiguous"))
                if n_amb:
                    desc += (f"; ambiguity detected for {n_amb} accepted particle(s): another "
                             "searched optimum within 2 nats differs by > 10 nm (Ambiguous column)")
                n_low = sum(1 for r in res["table"] if r.get("accepted")
                            and "low occupancy" in str(r.get("flags")))
                if n_low:
                    desc += f"; {n_low} accepted fit(s) with low corner occupancy (Flags column)"
                not_traces = {k: n for k, n in (res.get("occupancy_from") or {}).items()
                              if k != gfit.OCCUPANCY_TRACES}
                if not_traces:
                    desc += "; corner occupancy not on trace centroids for " + ", ".join(
                        f"{n} fit(s): {k}" for k, n in not_traces.items())
                comparison = res.get("model_comparison")
                if comparison:
                    prefs = ", ".join(f"{n} {label}" for label, n in sorted(
                        comparison["preferred"].items(), key=lambda kv: -kv[1])) or "none"
                    cover = ", ".join(f"{c['label']} {c['available']}/{c['of']}"
                                      for c in comparison["coverage"].values())
                    desc += (f"; model comparison (AICc) over {comparison['compared']} accepted "
                             f"crop(s): {comparison['complete']} complete ({prefs}; "
                             f"{comparison['decisive']} decisive), {comparison['incomplete']} "
                             f"incomplete (an alternative fit failed; never counted as decisive); "
                             f"alternatives compared: {cover}; "
                             f"{comparison['population_note']}")
                desc = _with_overlap(desc, report)
                mats = res.get("particle_transforms", [])
                prov = _provenance(g_settings, report, desc, res["table"])
                if comparison:
                    prov["model_comparison"] = pa.json_ready(comparison)
                extra = {
                    "table": res.get("table", []), "min_gof": gmingof, "mode": "geomfit",
                    "fits": res.get("fits", []), "aligned": res.get("aligned", []),
                    "symmetry": gsym, "particle_transforms": mats,
                    "provenance": prov}
                if mc["channels"]:
                    extra["channels"] = {name: pa.pool_transformed(pl, mats)
                                         for name, pl in mc["channels"].items()}
                    extra.update({"ref_name": mc["ref_name"], "luts": mc["luts"],
                                  "ref_lut": mc["ref_lut"]})
                return res["average_loc"][:, :3], desc, extra
        else:
            particles = grouped
            box, px = float(self._box_size.value()), float(self._pixel.value())
            n_ang = int(self._angles.value())
            tilt = bool(self._tilt_correct.isChecked())
            tilt_axis = str(self._tilt_axis.currentData())
            ring_options = {"tilt_max_deg": float(self._ring_tilt_max.value()),
                            "inter_min_nm": float(self._ring_inter_min.value())}
            tilt_tag = ((", tilt-corrected (double ring)" if tilt_axis == "ring"
                         else ", tilt-corrected (PCA)") if tilt else "")
            # Multi-channel: capture the other channels' per-particle points (UI
            # thread) so the worker can replay the reference's per-particle transform.
            mc = self._multichannel_data()
            n_locs = len(self._particles)

            ring_prep = tilt and tilt_axis == "ring"
            max_shift = float(self._ring_max_shift.value()) if ring_prep else 0.0
            img_settings = dict(box_nm=box, pixel_nm=px, n_angles=n_ang, sigma_nm=px,
                                correct_tilt=tilt, tilt_axis=tilt_axis, ring_options=ring_options,
                                max_shift_nm=max_shift if max_shift > 0 else None,
                                subpixel=bool(self._subpixel.isChecked()))
            # Optional second pass (both off by default): leave out flagged particles
            # so they shape no reference. The limit applies only with a shift window.
            second = {"score_outliers": bool(self._second_outliers.isChecked()),
                      "at_limit": bool(ring_prep and max_shift > 0
                                       and self._second_limit.isChecked())}
            protected = set(v_accept)              # a table re-run: its column is the selection

            def _second_pass(res, run):
                """Run again without the flagged accepted particles, when asked for.
                The first pass's exclusions stay; a particle the fit table accepts is
                never left out. Records what was asked and what was left out."""
                if not (second["score_outliers"] or second["at_limit"]):
                    return res
                left: dict = {}
                for i, r in enumerate(res.get("table", [])):
                    if not r.get("accepted") or i in protected:
                        continue
                    if second["score_outliers"] and r.get("score_outlier"):
                        left[i] = "score outlier (first pass)"
                    elif second["at_limit"] and r.get("at_limit"):
                        left[i] = "shift at the search limit (first pass)"
                info = {"requested": dict(second),
                        "left_out": {str(i + 1): why for i, why in sorted(left.items())},
                        "first_pass": {"n_accepted": res.get("n_accepted"),
                                       "status": res.get("status"),
                                       "score_outlier_rule": res.get("score_outlier_rule")}}
                if left:
                    res = run(left)
                res["second_pass"] = info
                return res

            def _image_summary(res) -> str:
                """Exclusions and limits the table shows, for the result line."""
                rows = res.get("table", [])
                qc = sum(1 for r in rows if r.get("qc") and not r["qc"].startswith("duplicate"))
                lim = sum(1 for r in rows if r.get("accepted") and r.get("at_limit"))
                out_n = sum(1 for r in rows if r.get("accepted") and r.get("score_outlier"))
                out = ""
                if qc:
                    out += f"; {qc} kept out by the checks (QC column)"
                if lim:
                    out += f"; {lim} accepted shift(s) at the search limit (At limit column)"
                if out_n:
                    out += f"; {out_n} accepted score outlier(s) (Score outlier column)"
                left = ((res.get("second_pass") or {}).get("left_out")) or {}
                if left:
                    out += f"; second pass without {len(left)} flagged particle(s)"
                return out

            def _extra(res, geom, report, settings, desc):
                """Result payload for the UI thread: channel pooling (multi-channel)
                + the per-particle table + per-particle transforms + geometry (for
                the inspector overlay) + the run record."""
                e: dict = {}
                _merge_overlap(res.get("table", []), report)
                if mc["channels"]:
                    mats = res.get("particle_transforms", [])
                    e["channels"] = {name: pa.pool_transformed(pl, mats)
                                     for name, pl in mc["channels"].items()}
                    e.update({"ref_name": mc["ref_name"], "luts": mc["luts"],
                              "ref_lut": mc["ref_lut"]})
                prov = _provenance(settings, report, desc, res.get("table", []))
                prov["score_outlier_rule"] = pa.json_ready(res.get("score_outlier_rule"))
                if res.get("second_pass") is not None:
                    prov["second_pass"] = pa.json_ready(res["second_pass"])
                e.update({"table": res.get("table", []), "mode": method, "geom": geom,
                          "status": res.get("status"),
                          "particle_transforms": res.get("particle_transforms", []),
                          "candidate_transforms": res.get("candidate_transforms"),
                          "provenance": prov})
                return e

            if method == "template":
                key = self._geom_combo.currentData()
                key_label = _template_model_spec(key)[0]
                params = {k: s.value() for k, s in self._template_spins.items()}
                try:
                    tmpl = pa.geometry_template_image(key, params, box, px, sigma_nm=px)
                except (ValueError, MemoryError, OverflowError) as exc:
                    lease.release()
                    self._status.setText(f"Could not prepare template: {exc}")
                    return
                period = pa.template_rotation_period(key, params)
                t_settings = {**img_settings, "rotation_period_deg": period, "template": key,
                              "template_params": params, "second_pass": dict(second)}

                def compute(progress):
                    report = po.source_overlap(ov_snapshot)

                    def run(extra):
                        return pa.average_particles(
                            particles, mode="template", template_img=tmpl,
                            exclude={**extra, **_excluded(report)}, override_qc=v_accept,
                            crop_boxes=crop_boxes, progress=progress,
                            rotation_period_deg=period, **img_settings)

                    res = _second_pass(run({}), run)
                    desc = _with_overlap(f"template '{key_label}'{tilt_tag}" + _image_summary(res),
                                         report)
                    return res["points"], desc, _extra(res, (key, params), report, t_settings, desc)
            else:
                n_iter = int(self._iters.value())
                conv_tol = float(self._conv_tol.value())
                assisted = method == "npc_free"
                sym_kw = (dict(reference_symmetry=_NPC_FOLD, rotation_period_deg=360.0 / _NPC_FOLD)
                          if assisted else {})
                f_settings = {**img_settings, **sym_kw, "n_iter": n_iter, "tol": conv_tol,
                              "second_pass": dict(second)}
                label = (f"NPC-assisted reference averaging ({_NPC_FOLD}-fold)" if assisted
                         else "template-free")

                def compute(progress):
                    report = po.source_overlap(ov_snapshot)

                    def run(extra):
                        return pa.average_particles(
                            particles, mode="free", n_iter=n_iter, tol=conv_tol,
                            exclude={**extra, **_excluded(report)}, override_qc=v_accept,
                            crop_boxes=crop_boxes, progress=progress, **sym_kw, **img_settings)

                    res = _second_pass(run({}), run)
                    desc = _with_overlap(
                        f"{label}, {res.get('iterations', 0)} iter ({res.get('status', '')})"
                        f"{tilt_tag}" + _image_summary(res), report)
                    return res["points"], desc, _extra(res, None, report, f_settings, desc)

        self._pending = {"n_in": n_in, "method": method, "sources": self._n_sources(),
                         "particles_snapshot": grouped, "pool": list(self._particles)}
        self._last_pct = -1
        self._state.log(f"Particle average ({method}): averaging {n_in} collected particle(s)…")
        self._state.log_progress(format_progress_bar(0.0))
        self._state.status_progress(f"Particle averaging ({method})", 0.0)
        self._status.setText("Averaging… (progress in the main window status bar + Log; "
                             "the app stays responsive)")
        self._run_btn.setEnabled(False)

        task = _AverageTask(compute, resource_lease=lease)
        task.signals.progress.connect(self._on_progress)
        task.signals.done.connect(lambda result: self._on_done(*result))
        task.signals.failed.connect(self._on_failed)
        task.signals.cancelled.connect(self._on_cancelled)

        def finished():
            # As the split-half path: the dialog keeps the runnable until its
            # queued finished signal arrives (done/failed/cancelled can be
            # delivered first), and disconnects only after this callback returns.
            from functools import partial

            QTimer.singleShot(0, partial(detach_task_signals, task))
            if self._task is task:
                self._task = None

        task.signals.finished.connect(finished)
        self._task = task
        from minflux_viewer.ui.common.background_tasks import shared_thread_pool

        shared_thread_pool("particle-average").start(task)

    def _on_progress(self, done: int, total: int) -> None:
        if total <= 0:
            return
        pct = int(done / total * 100)
        if pct != self._last_pct:                            # throttle to whole-percent updates
            self._last_pct = pct
            self._state.log_progress(format_progress_bar(done / total))
            self._state.status_progress(
                f"Particle averaging ({self._pending.get('method', '')})", done / total)

    def _on_done(self, pts, desc: str, extra=None) -> None:
        # self._task stays set until the task's queued finished signal (see
        # _start_run); the result is complete here, so the button is free.
        self._run_btn.setEnabled(True)
        self._state.log_progress(format_progress_bar(1.0, done=True), final=True)
        self._state.status_message.emit("Particle average: done.")
        extra = extra if isinstance(extra, dict) else {}
        method = self._pending.get("method", "")
        pts_arr = np.asarray(pts)
        # Stash everything the per-particle inspector needs (snapshot at run time).
        # The inspector and the rebuild need every particle's transform, including
        # the excluded ones (a hand-accepted particle is re-pooled from it).
        cand = extra.get("candidate_transforms")
        provenance = extra.get("provenance")
        # This run's context. Its table window keeps it (every action of that
        # window reads it, never a later run's); self._insp is only the latest.
        ctx = {
            "method": method,
            "run_id": (provenance or {}).get("run_id"),
            "particles": self._pending.get("particles_snapshot") or [],
            "ptransforms": cand if cand is not None else extra.get("particle_transforms"),
            "provenance": provenance,
            "geom": extra.get("geom"),
            "reference": pts_arr[:, :3] if (method in ("free", "npc_free") and pts_arr.size) else None,
            "fits": extra.get("fits"),
            "aligned": extra.get("aligned"),
            "symmetry": extra.get("symmetry", 8),
            "table": extra.get("table") or [],
            "pool": self._pending.get("pool"),          # the particles the rows refer to
        }
        self._insp = ctx
        # A per-particle fit table is shown for every method — even if nothing was
        # pooled, so the user can see *why* (e.g. all rejected by the GoF gate).
        table = extra.get("table")
        if table:
            self._show_fit_table(table, method, extra.get("min_gof"), provenance=provenance,
                                 ctx=ctx)
        if provenance:
            mods = provenance.get("module_sha256") or {}
            self._state.log(
                f"Particle average run record: {method} revision "
                f"{provenance.get('algorithm_revision')}, app {provenance.get('app_version')}"
                f"{' (frozen)' if provenance.get('frozen') else ''}, modules "
                + ", ".join(f"{k} {str(v)[:10]}" for k, v in mods.items())
                + " (full record in the result's metadata and beside a saved table).")
            if provenance.get("summary_text"):
                self._state.log(f"Particle average summary: {provenance['summary_text']}")
        pts = np.asarray(pts)
        if pts.ndim != 2 or pts.shape[0] == 0:
            text = _nothing_pooled_text(method, table or [], extra.get("status"))
            self._status.setText(text)
            self._state.log(f"Particle average ({method}): {text}")
            return
        n_in = self._pending.get("n_in", len(self._particles))
        method = self._pending.get("method", "")
        channels = (extra or {}).get("channels") if isinstance(extra, dict) else None
        log = (f"Particle average ({desc}): pooled {n_in} collected particle(s) "
               f"({pts.shape[0]:,} localizations) from {self._pending.get('sources', 1)} dataset(s).")
        try:
            if channels:
                # Multi-channel: reference average + each other channel (transform
                # replayed) as a combined overlay.
                ref_name = (extra or {}).get("ref_name") or "reference"
                luts = (extra or {}).get("luts") or {}
                chan_data = {ref_name: pts[:, :3]}
                for name, cp in channels.items():
                    arr = np.asarray(cp)
                    if arr.ndim == 2 and arr.shape[0]:
                        chan_data[name] = arr[:, :3]
                log += f"  Multi-channel overlay: {', '.join(chan_data)}."
                self._owner.add_particle_average_overlay(
                    chan_data, luts=luts, name=f"Particle avg [{n_in}p, {method}]",
                    log_message=log, run_record=provenance)
            else:
                self._owner.add_particle_average_dataset(
                    pts[:, :3], name=f"Particle avg [{n_in}p, {method}]", log_message=log,
                    run_record=provenance)
        except Exception as exc:                              # pragma: no cover - defensive
            self._status.setText(f"Average computed but display failed: {exc}")
            return
        self._status.setText(
            f"Averaged {n_in} particles · {pts.shape[0]:,} locs ({desc}). "
            "Opened render view (switch to 3-D for depth).")

    def _show_fit_table(self, table, method, min_gof=None, provenance=None, ctx=None) -> None:
        """Open the run's table window. Its actions are bound to *ctx*, the run
        that made it: an older window keeps acting on its own run's particles,
        transforms and pool, whatever ran since."""
        ctx = ctx if ctx is not None else getattr(self, "_insp", None)
        owner = self._owner if self._owner is not None else self
        if method == "geomfit":
            columns = GEOM_COLS
            n_acc = sum(1 for r in table if r.get("accepted"))
            header = f"{len(table)} particle(s) fitted"
            if min_gof is not None:
                header += f"   (min GoF = {min_gof:g})"
            log = (f"Particle fit table: {n_acc}/{len(table)} particle(s) passed the "
                   f"convergence and GoF gates (min GoF {min_gof:g}).")
        else:
            columns = IMAGE_COLS
            if table and all(r.get("aligned") is False for r in table):
                header = (f"{len(table)} particle(s) — {method}: no reference could be "
                          "learned, so none is aligned")
            else:
                header = f"{len(table)} particle(s) aligned — {method}"
            log = f"Particle fit table: {len(table)} particle(s) ({method})."
        win = ParticleFitTableWindow(
            table, columns=columns, header=header, min_gof=min_gof,
            on_show=lambda idx: self._show_particle(idx, ctx=ctx),
            on_rebuild=lambda sel: self._rebuild_average(sel, ctx=ctx),
            owner=owner, provenance=provenance,
            summary=(provenance or {}).get("summary_text"),
            on_split_half=lambda sel: self._split_half(sel, ctx=ctx),
            on_rerun=((lambda flags: self._rerun_with_verdicts(flags, ctx=ctx))
                      if method in _IMAGE_METHODS else None))
        from minflux_viewer.ui.common.modeless import show_modeless
        show_modeless(win, owner)
        self._fit_table_win = win               # keep a reference
        self._state.log(log + "  Double-click a row (or 'Show selected particle') to "
                        "inspect its point cloud + fitted model; double-click its "
                        "Accepted cell to accept/reject that particle by hand.")

    def _show_particle(self, idx: int, ctx: dict | None = None) -> None:
        """Open the per-particle inspector (point cloud + fitted model) for row
        *idx* of the run *ctx* (default: the latest run)."""
        ctx = ctx if ctx is not None else getattr(self, "_insp", None)
        if not ctx:
            return
        from minflux_viewer.ui.analysis.particle_inspector import ParticleInspectorWindow
        from minflux_viewer.ui.common.modeless import show_modeless
        method = ctx["method"]
        try:
            if method in _IMAGE_METHODS:
                parts = ctx["particles"]
                if not (0 <= idx < len(parts)):
                    return
                p = np.asarray(parts[idx], float)
                mats = ctx.get("ptransforms")
                aligned = (pa.apply_particle_transform(p, mats[idx])
                           if mats and idx < len(mats) and mats[idx] is not None else _as_xyz(p))
                model_pts = model_curves = None
                if method == "template" and ctx.get("geom"):
                    key, params = ctx["geom"]
                    model_pts, model_curves = pa.geometry_outline(key, params)
                elif method in ("free", "npc_free") and ctx.get("reference") is not None:
                    model_pts = _decimate(ctx["reference"], 6000)     # pooled average as reference
                win = ParticleInspectorWindow(
                    title=f"Particle {idx + 1} — {method}", cloud=aligned,
                    model_points=model_pts, model_curves=model_curves,
                    is_3d=_has_z(aligned), owner=self._owner,
                    prefs=self._state.prefs)
            elif method == "geomfit":
                from minflux_viewer.analysis import npc_geomfit as gfit
                table, fits, aligned = (ctx.get("table") or [], ctx.get("fits") or [],
                                        ctx.get("aligned") or [])
                sym = int(ctx.get("symmetry", 8))
                if not (0 <= idx < len(table)):
                    return
                fit = fits[idx] if idx < len(fits) else None
                A = aligned[idx] if idx < len(aligned) else None
                if A is None and fit and fit.get("candidate_valid"):
                    A = gfit.align_to_canonical(ctx["particles"][idx], fit, sym)
                cloud = np.asarray(A, float)[:, :3] if A is not None else np.empty((0, 3))
                model_pts = model_curves = None
                if fit and fit.get("candidate_valid"):
                    # aligned points are canonical → overlay the canonical model (phase 0)
                    model_pts, model_curves = gfit.canonical_overlay(fit["radius"], fit["inter"], sym)
                win = ParticleInspectorWindow(
                    title=(f"Particle {idx + 1} — NPC model fit"
                           + (" (not converged)" if fit and not fit.get("converged") else "")), cloud=cloud,
                    model_points=model_pts, model_curves=model_curves, is_3d=True,
                    owner=self._owner, prefs=self._state.prefs)
            else:
                return
        except Exception as exc:                                      # pragma: no cover - defensive
            self._status.setText(f"Could not open particle view: {exc}")
            return
        show_modeless(win, self._owner if self._owner is not None else self)

    def _split_half(self, selected: list, ctx: dict | None = None) -> None:
        """Split-half check over the accepted particles (*selected*, original
        indices) of the run *ctx* (default: the latest run): two halves of whole
        independent groups, averaged separately, shown
        as a two-channel overlay with their image agreement (and, for the model
        fit, each half's medians). For the fixed-reference methods (model fit,
        template) the existing per-particle alignments are re-pooled; the
        learned-reference methods are re-run on each half and half B is then
        registered onto half A. Everything comes from that run's snapshot."""
        ctx = ctx if ctx is not None else getattr(self, "_insp", None)
        if not ctx:
            return
        if self._task is not None:
            self._status.setText("An averaging is running; try the split-half check afterwards.")
            return
        method = ctx["method"]
        table = ctx.get("table") or []
        chosen = set(int(i) for i in selected)
        rows = [dict(r, accepted=(i in chosen)) for i, r in enumerate(table)]
        halves = pstats.split_halves(rows, seed=0)
        if not halves["available"]:
            msg = f"Split-half check unavailable: {halves['reason']}."
            self._status.setText(msg)
            self._state.log(msg)
            return
        a, b = halves["a"], halves["b"]
        prov = ctx.get("provenance") or {}
        settings = prov.get("settings") or {}
        box = float(settings.get("box_nm", pa.DEFAULT_BOX_NM))
        px = float(settings.get("pixel_nm", pa.DEFAULT_PIXEL_NM))
        sigma = float(settings.get("sigma_nm") or px)
        info = {"seed": halves["seed"], "n_groups": halves["n_groups"], "method": method,
                "from_run": ctx.get("run_id"),
                "independence": halves["independence"],
                "half_a": [i + 1 for i in a], "half_b": [i + 1 for i in b]}
        aligned = ctx.get("aligned") or []
        if method == "geomfit":
            for key, half in (("a", a), ("b", b)):
                for col in ("diameter", "inter"):
                    vals = [float(table[i][col]) for i in half if np.isfinite(table[i].get(col, np.nan))]
                    info[f"median_{col}_{key}"] = float(np.median(vals)) if vals else float("nan")
        parts = ctx.get("particles") or []
        mats = ctx.get("ptransforms") or []
        learned = method in ("free", "npc_free")
        info["frc_note"] = (
            "Half B is registered onto half A; learned-reference split-half FRC is mildly optimistic."
            if learned else "Fixed per-particle alignments; the halves are not registered to each other.")
        keys = ("box_nm", "pixel_nm", "n_angles", "sigma_nm", "correct_tilt", "tilt_axis",
                "ring_options", "max_shift_nm", "n_iter", "tol", "reference_symmetry",
                "rotation_period_deg", "subpixel")
        kw = {k: settings[k] for k in keys if settings.get(k) is not None}
        period = float(kw.get("rotation_period_deg", 360.0))
        inputs = aligned if method == "geomfit" else parts
        half_a, half_b = ([inputs[i] for i in idx if i < len(inputs) and inputs[i] is not None]
                          for idx in (a, b))
        reg_angles = 72                                      # register_onto's search
        # Admission before submission: both halves' inputs and pooled results
        # (half A is kept while half B runs), each half's concurrent angle stacks,
        # and the registration of half B's pooled points onto half A.
        from minflux_viewer.core.job_resources import JOB_RESOURCES, ResourceAdmissionError

        sizes = [int(np.asarray(p).shape[0]) for p in half_a + half_b]
        n_b = sum(int(np.asarray(p).shape[0]) for p in half_b)
        payload = sum(np.asarray(p).nbytes for p in half_a + half_b)
        try:
            estimate = pstats.half_frc_bytes(box) + 8 * payload
        except ValueError as exc:
            self._status.setText(f"Split-half check not started: {exc}")
            return
        if learned:
            estimate += (_image_job_bytes(payload,
                                     box_nm=box, pixel_nm=px,
                                     n_angles=int(kw.get("n_angles", pa.DEFAULT_N_ANGLES)),
                                     n_particles=max(len(half_a), len(half_b)),
                                     peak_points=max(sizes, default=0))
                    + _image_job_bytes(0, box_nm=box, pixel_nm=px, n_angles=reg_angles,
                                       n_particles=1, peak_points=n_b))
        try:
            lease = JOB_RESOURCES.acquire(estimate)
        except ResourceAdmissionError as exc:
            msg = f"Split-half check not started: {exc}"
            self._status.setText(msg)
            self._state.log(msg)
            return

        def compute(progress):
            # Each half is exactly its accepted particles: a hand verdict that
            # overrode an NPC check holds here too.
            run_info = dict(info)
            if learned:
                ra = pa.average_template_free(half_a, override_qc=range(len(half_a)), **kw)
                progress(1, 3)
                rb = pa.average_template_free(half_b, override_qc=range(len(half_b)), **kw)
                ref, moved, reg = pstats.register_onto(ra["points"], rb["points"], box_nm=box,
                                                   pixel_nm=px, sigma_nm=sigma, n_angles=reg_angles,
                                                   rotation_period_deg=period)
                run_info["registration_b_onto_a"] = reg
            elif method == "template":
                ref, moved = (pa.pool_transformed([parts[i] for i in idx], [mats[i] for i in idx])
                              for idx in (a, b))
            else:
                ref, moved = (np.vstack(half) if half else np.empty((0, 3))
                              for half in (half_a, half_b))
            progress(2, 3)
            run_info["image_agreement"] = pstats.image_agreement(
                ref, moved, box_nm=box, pixel_nm=px, sigma_nm=sigma)
            frc = pstats.half_frc(ref, moved, box, pixel_nm=1.0)
            progress(3, 3)
            return ref, "split-half", {"half_b": moved, "info": run_info, "frc": frc}

        def done(result):
            self._run_btn.setEnabled(True)
            ref, _desc, extra = result
            self._finish_split_half(ref, extra["half_b"], extra["info"], prov, extra["frc"])

        def failed(msg):
            self._run_btn.setEnabled(True)
            self._status.setText(f"Split-half check failed: {msg}")

        task = _AverageTask(compute, description="Particle average split-half check",
                            resource_lease=lease)
        task.signals.done.connect(done)
        task.signals.failed.connect(failed)
        task.signals.cancelled.connect(lambda: failed("cancelled"))

        def finished():
            # Disconnect after this queued callback returns. Destroying its
            # Python closure while Qt is invoking it is unsafe on some builds.
            from functools import partial

            QTimer.singleShot(0, partial(detach_task_signals, task))
            # Keep the runnable alive until its queued finished signal arrives;
            # done/failed can be delivered before the worker emits finished.
            self._task = None

        task.signals.finished.connect(finished)
        self._task = task
        self._run_btn.setEnabled(False)
        self._status.setText("Split-half check: preparing halves and fine-grid FRC…")
        from minflux_viewer.ui.common.background_tasks import shared_thread_pool

        shared_thread_pool("particle-average").start(task)

    def _finish_split_half(self, A, B, info, prov, frc) -> None:
        """Report the two half averages and open them as an overlay."""
        from dataclasses import asdict

        A, B = np.asarray(A, float), np.asarray(B, float)
        if A.ndim != 2 or B.ndim != 2 or not A.shape[0] or not B.shape[0]:
            self._status.setText("Split-half check: a half produced no localizations.")
            return
        r = info["image_agreement"]
        info["frc"] = pa.json_ready(asdict(frc))
        text = (f"Split-half check ({info['n_groups']} independent groups; halves of "
                f"{len(info['half_a'])} and {len(info['half_b'])} particles): image agreement "
                f"r = {r:.3f} (descriptive, not a resolution certificate)")
        text += (f"; XY FRC (1/7) {frc.resolution_nm:.2f} nm" if np.isfinite(frc.resolution_nm)
                 else f"; XY FRC unavailable: {frc.status}")
        text += f"; {info['frc_note']}"
        if info["independence"].get("note"):
            text += f"; {info['independence']['note']}"
        if "median_diameter_a" in info:
            text += (f"; median diameter {info['median_diameter_a']:.1f} / "
                     f"{info['median_diameter_b']:.1f} nm, inter-ring "
                     f"{info['median_inter_a']:.1f} / {info['median_inter_b']:.1f} nm")
        self._state.log(text + ".")
        self._status.setText(text + ".")
        from minflux_viewer.ui.common.modeless import show_modeless

        win = _ParticleHalfFRCWindow(frc, text)
        show_modeless(win, self._owner if isinstance(self._owner, QWidget) else self)
        self._half_frc_win = win
        if self._owner is not None and hasattr(self._owner, "add_particle_average_overlay"):
            record = {**prov, "split_half": pa.json_ready(info)} if prov else None
            try:
                self._owner.add_particle_average_overlay(
                    {"half A": A, "half B": B}, luts={},
                    name=f"Particle avg split-half [{info.get('method', '')}]",
                    log_message=None, run_record=record)
            except Exception as exc:                                  # pragma: no cover - defensive
                self._status.setText(f"Split-half computed but display failed: {exc}")

    def _rerun_with_verdicts(self, flags: list, ctx: dict | None = None) -> None:
        """Run the method of the run *ctx* (the table's own; default: the latest
        run) again with the table's **whole** Accepted column (image methods).

        * Every accepted row takes part, even where an NPC check would keep it
          out (``override_qc``; its flags say so).
        * Every rejected row stays out -- rejected by hand, by the filter, or by
          the run itself, including a row that had no usable point -- even
          where the current settings would accept it (a larger box can make
          such a particle usable).
        * Hard exclusions hold whatever the column says: the averager still
          checks every particle for a usable point under the current settings,
          and the worker still excludes verified duplicates.

        The full selection is sent, not the change against the table's run, so
        a repeated re-run keeps every earlier verdict. The dialog's current
        settings are used. Refused unless the particle list is still the one
        that run used (same objects) and the method is the same."""
        ctx = ctx if ctx is not None else getattr(self, "_insp", None)
        if not ctx or ctx.get("method") not in _IMAGE_METHODS:
            return
        if self._task is not None:
            self._status.setText("An averaging is running; re-run with the verdicts afterwards.")
            return
        pool = ctx.get("pool") or []
        if len(pool) != len(self._particles) or any(a is not b for a, b in zip(pool, self._particles)):
            self._status.setText("The particle list changed since this table was made; its "
                                 "verdicts no longer apply. Run the average again instead.")
            return
        method = ctx["method"]
        if self._method.currentData() != method:
            self._status.setText(f"The table is from the '{method}' method; select it again to "
                                 "re-run with the table's verdicts.")
            return
        table = ctx.get("table") or []
        flags = [bool(f) for f in flags]
        if len(flags) != len(table):
            return
        accept = [i for i, ok in enumerate(flags) if ok]
        # Every rejected row, whatever its earlier validity: usability depends
        # on the current settings, so an earlier verdict must not lapse with it.
        reject = {i: _table_reason(table[i]) for i, ok in enumerate(flags) if not ok}
        self._state.log(f"Particle average ({method}): re-run with the fit table's verdicts "
                        f"({len(accept)} accepted, {len(flags) - len(accept)} kept out).")
        self._start_run({"accept": accept, "reject": reject, "from_run": ctx.get("run_id")})

    def _rebuild_average(self, selected: list, ctx: dict | None = None) -> None:
        """Re-pool only the accepted particles (fit verdict + filter + any hand-set
        ones) of the run *ctx* (the table's own; default: the latest run) into a
        new averaged view. Cheap: it re-applies that run's per-particle
        transforms (image) / stacks its cached aligned points (geometry fit) —
        no re-fit. A particle without an alignment in the run (no reference was
        learned) cannot be re-pooled and is reported."""
        ctx = ctx if ctx is not None else getattr(self, "_insp", None)
        if not ctx or not selected:
            self._status.setText("No accepted particles to rebuild the average.")
            return
        method = ctx["method"]
        unaligned: list = []
        try:
            if method in _IMAGE_METHODS:
                parts = ctx.get("particles") or []
                mats = ctx.get("ptransforms") or []
                unaligned = [i for i in selected if i >= len(mats) or mats[i] is None]
                skip = set(unaligned)
                selected = [i for i in selected if i not in skip]
                sub_p = [parts[i] for i in selected if i < len(parts)]
                sub_m = [mats[i] for i in selected if i < len(mats)]
                pooled = pa.pool_transformed(sub_p, sub_m) if (sub_m and sub_p) else np.empty((0, 3))
            else:                                                     # geomfit
                aligned = ctx.get("aligned") or []
                arrs = [np.asarray(aligned[i], float)[:, :3] for i in selected
                        if i < len(aligned) and aligned[i] is not None
                        and np.asarray(aligned[i]).size]
                pooled = np.vstack(arrs) if arrs else np.empty((0, 3))
        except Exception as exc:                                      # pragma: no cover - defensive
            self._status.setText(f"Rebuild failed: {exc}")
            return
        pooled = np.asarray(pooled)
        no_alignment = (f"{len(unaligned)} accepted particle(s) have no alignment in this run "
                        "(no reference could be learned); use 'Re-run with these verdicts'"
                        if unaligned else "")
        if pooled.ndim != 2 or pooled.shape[0] == 0:
            self._status.setText(f"The selection produced no localizations to average"
                                 f"{': ' + no_alignment if no_alignment else ''}.")
            return
        if self._owner is None or not hasattr(self._owner, "add_particle_average_dataset"):
            return
        k, n = len(selected), len(ctx.get("table") or [])
        name = f"Particle avg [{k}/{n} accepted, {method}]"
        log = (f"Rebuilt particle average from {k}/{n} accepted particle(s) ({method}): "
               f"{pooled.shape[0]:,} localization(s)"
               f"{'; ' + no_alignment + ' (left out)' if no_alignment else ''}.")
        prov = ctx.get("provenance")
        rebuild = {"accepted_particles": [int(i) + 1 for i in selected]}
        if unaligned:
            rebuild["left_out_without_alignment"] = [int(i) + 1 for i in unaligned]
        record = {**prov, "rebuild": rebuild} if prov else None
        try:
            self._owner.add_particle_average_dataset(pooled[:, :3], name=name, log_message=log,
                                                     run_record=record)
        except Exception as exc:                                      # pragma: no cover - defensive
            self._status.setText(f"Rebuilt average but display failed: {exc}")
            return
        self._state.log(log)
        self._status.setText(
            f"Rebuilt average from {k}/{n} accepted particles ({pooled.shape[0]:,} locs) — "
            "opened a new view.")

    def _on_failed(self, msg: str) -> None:
        self._run_btn.setEnabled(True)                     # _task: cleared at finished
        self._state.log_progress("=" * 10 + "  FAILED  " + "=" * 10, final=True)
        self._state.status_message.emit("Particle average: failed.")
        self._status.setText(f"Averaging failed: {msg}")

    def _on_cancelled(self) -> None:
        self._run_btn.setEnabled(True)                     # _task: cleared at finished
        self._state.log_progress("=" * 10 + "  CANCELLED  " + "=" * 10, final=True)
        self._state.status_message.emit("Particle average: cancelled.")
        self._status.setText("Averaging cancelled.")

    def closeEvent(self, event) -> None:
        from minflux_viewer.ui.common.background_tasks import retire_background_tasks

        if self._task is not None:
            retire_background_tasks(
                [self._task],
                signal_names=("progress", "done", "failed", "cancelled"),
            )
            self._task = None
        self._pending.clear()
        from minflux_viewer.ui.common.qt_lifecycle import dispose_plot_widgets

        # Retire the pyqtgraph plots last, after this window's own
        # teardown, so nothing here touches an already-inert plot.
        dispose_plot_widgets(self)
        super().closeEvent(event)

    def _n_sources(self) -> int:
        return len({p.source for p in self._particles})


class _ParticleHalfFRCWindow(QDialog):
    """The existing FRC curve panel for a precomputed particle-half result."""

    def __init__(self, result, text):
        super().__init__()
        from minflux_viewer.ui.analysis.precision_analysis import _frc_curve_plot

        self.setWindowTitle("Particle average — split-half FRC")
        self.resize(820, 560)
        root = QVBoxLayout(self)
        label = QLabel(text)
        label.setWordWrap(True)
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        root.addWidget(label)
        root.addWidget(_frc_curve_plot(result))
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.close)
        root.addWidget(buttons)

    def closeEvent(self, event) -> None:
        from minflux_viewer.ui.common.qt_lifecycle import dispose_plot_widgets

        dispose_plot_widgets(self)
        super().closeEvent(event)


class ParticleSaveDialog(QDialog):
    """Save-time options: how much per-localization information to store."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Save particle set")
        self.setModal(True)
        root = QVBoxLayout(self)
        root.addWidget(QLabel("Store per localization:"))
        self._content = QComboBox()
        self._content.addItem("Coordinates + tid + sub-unit only (smallest)", "loc_tid")
        self._content.addItem("Coordinates + all attributes (recommended)", "all")
        self._content.setCurrentIndex(1)
        root.addWidget(self._content)
        self._raw = QCheckBox("Include raw localization (loc_x/y/z, metres) for provenance")
        self._raw.setChecked(True)
        root.addWidget(self._raw)
        hint = QLabel("xnm/ynm/znm (re-zeroed, analysis-ready) are always written. "
                      "Raw loc is provenance only — never re-corrected on load.")
        hint.setStyleSheet("color:#888;")
        hint.setWordWrap(True)
        root.addWidget(hint)
        self._content.currentIndexChanged.connect(
            lambda: self._raw.setEnabled(self._content.currentData() == "all"))
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                              | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        root.addWidget(bb)

    def get_options(self) -> dict | None:
        if self.exec() != QDialog.DialogCode.Accepted:
            return None
        content = self._content.currentData()
        return {"content": content,
                "include_raw_loc": bool(self._raw.isChecked()) and content == "all"}


class ParticleLoadDialog(QDialog):
    """Choose what to load: a particle-set .h5, or a data + detection-ROI(.json) pair."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Load particles")
        self.setModal(True)
        self.resize(480, 0)
        self._set_paths: list[str] = []       # one or more particle-set files
        root = QVBoxLayout(self)
        root.addWidget(QLabel("Source:"))
        self._mode = QComboBox()
        self._mode.addItem("Particle set file(s) (.h5)", "particle_set")
        self._mode.addItem("Data + detection ROI (.json) pair", "data_roi")
        self._mode.currentIndexChanged.connect(self._sync)
        root.addWidget(self._mode)

        self._set_row, self._set_edit = self._file_row("Particle set(s):")
        self._data_row, self._data_edit = self._file_row("Data file:")
        self._roi_row, self._roi_edit = self._file_row("ROI .json:")
        for row in (self._set_row, self._data_row, self._roi_row):
            root.addLayout(row)

        hint = QLabel("Select one or more particle-set files to pool all their "
                      "particles at once. A data + ROI pair instead crops + re-zeroes "
                      "particles from the box ROIs in the .json (e.g. detected NPCs) — "
                      "the dataset (.msr, .mat, .npy or a table) need not be open. "
                      "Every particle records which acquisition and rows it came from, "
                      "so particles that share localizations are recognised later.")
        hint.setStyleSheet("color:#888;")
        hint.setWordWrap(True)
        root.addWidget(hint)

        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                              | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        root.addWidget(bb)
        self._sync()

    def _file_row(self, label: str):
        row = QHBoxLayout()
        row.addWidget(QLabel(label))
        edit = QLineEdit()
        edit.setReadOnly(True)
        btn = QPushButton("Browse…")
        btn.clicked.connect(lambda _=False, lbl=label, e=edit: self._browse(lbl, e))
        row.addWidget(edit, 1)
        row.addWidget(btn)
        return row, edit

    def _browse(self, label: str, edit: QLineEdit) -> None:
        if "Particle" in label:
            # Multiple particle-set files can be pooled in one load.
            paths, _ = QFileDialog.getOpenFileNames(
                self, "Select particle set file(s)", "",
                "MINFLUX particle set (*.h5 *.hdf5);;All files (*)")
            if paths:
                self._set_paths = list(paths)
                edit.setText(self._summarize(paths))
            return
        if "ROI" in label:
            filt = "ROI set (*.json);;All files (*)"
        else:
            filt = "MINFLUX data (*.msr *.mat *.npy *.csv *.tsv *.txt);;All files (*)"
        path, _ = QFileDialog.getOpenFileName(self, "Select file", "", filt)
        if path:
            edit.setText(path)

    @staticmethod
    def _summarize(paths: list[str]) -> str:
        names = ", ".join(Path(p).name for p in paths)
        return names if len(paths) == 1 else f"{len(paths)} files: {names}"

    @staticmethod
    def _row_visible(row, visible: bool) -> None:
        for i in range(row.count()):
            w = row.itemAt(i).widget()
            if w is not None:
                w.setVisible(visible)

    def _sync(self) -> None:
        m = self._mode.currentData()
        self._row_visible(self._set_row, m == "particle_set")
        self._row_visible(self._data_row, m == "data_roi")
        self._row_visible(self._roi_row, m == "data_roi")

    def get_spec(self) -> dict | None:
        if self.exec() != QDialog.DialogCode.Accepted:
            return None
        return self._build_spec()

    def _build_spec(self) -> dict | None:
        if self._mode.currentData() == "particle_set":
            return {"mode": "particle_set", "paths": list(self._set_paths)} if self._set_paths else None
        data, roi = self._data_edit.text().strip(), self._roi_edit.text().strip()
        return {"mode": "data_roi", "data_path": data, "roi_path": roi} if (data and roi) else None


# Column specs (label, row-key, display format) for each method's fit table.
IMAGE_COLS = [
    ("Particle", "particle", "{:d}"),
    ("Locs", "n_locs", "{:d}"),
    ("Angle (°)", "angle", "{:.1f}"),
    ("dx (nm)", "dx", "{:.1f}"),
    ("dy (nm)", "dy", "{:.1f}"),
    ("Shift (nm)", "shift_nm", "{:.1f}"),
    ("At limit", "at_limit", "{}"),
    ("Tilt (°)", "tilt", "{:.1f}"),
    ("Ring R (nm)", "ring_radius", "{:.1f}"),
    ("Ring sep. (nm)", "ring_sep", "{:.1f}"),
    ("Box margin (nm)", "box_margin_nm", "{:.1f}"),
    ("Box edge", "box_edge", "{}"),
    ("Score", "score", "{:.3f}"),
    ("LOO score", "loo_score", "{:.3f}"),
    ("Score outlier", "score_outlier", "{}"),
    ("QC", "qc", "{}"),
    ("Flags", "flags", "{}"),
    ("Overlap", "overlap", "{}"),
    ("Shared (%)", "shared_pct", "{:.0f}"),
    ("Overlaps", "overlaps", "{}"),
    ("Group", "group", "{:d}"),
    ("Accepted", "accepted", None),
]
GEOM_COLS = [
    ("Particle", "particle", "{:d}"),
    ("Locs", "n_locs", "{:d}"),
    ("Diameter (nm)", "diameter", "{:.1f}"),
    ("Inter-ring (nm)", "inter", "{:.1f}"),
    ("Rim (nm)", "rim", "{:.1f}"),
    ("Box margin (nm)", "box_margin_nm", "{:.1f}"),
    ("Box edge", "box_edge", "{}"),
    ("Tilt (°)", "tilt", "{:.1f}"),
    ("Phase (°)", "phase", "{:.1f}"),
    ("GoF (R²)", "gof", "{:.3f}"),
    ("RMSE (nm)", "rmse", "{:.2f}"),
    ("Converged", "converged", "{}"),
    ("At bound", "at_bound", "{}"),
    ("Start", "start", "{}"),
    ("Optimizer status", "optimizer_message", "{}"),
    ("Evaluations", "nfev", "{:d}"),
    ("SE diameter (nm)", "se_diameter", "{:.1f}"),
    ("SE inter-ring (nm)", "se_inter", "{:.1f}"),
    ("SE note", "se_note", "{}"),
    ("Ambiguous", "ambiguous", "{}"),
    ("Alt ΔNLL (nats)", "alt_dnll", "{:.2f}"),
    ("Alt diameter (nm)", "alt_diameter", "{:.1f}"),
    ("Alt inter-ring (nm)", "alt_inter", "{:.1f}"),
    ("Occupied corners", "occupied_corners", "{:d}"),
    ("Occupancy from", "occupancy_from", "{}"),
    ("Preferred model", "model_pref", "{}"),
    ("ΔAICc one ring", "d_aicc_one_ring", "{:.1f}"),
    ("ΔAICc fold − 1", "d_aicc_fold_minus", "{:.1f}"),
    ("ΔAICc fold + 1", "d_aicc_fold_plus", "{:.1f}"),
    ("QC", "qc", "{}"),
    ("Flags", "flags", "{}"),
    ("Overlap", "overlap", "{}"),
    ("Shared (%)", "shared_pct", "{:.0f}"),
    ("Overlaps", "overlaps", "{}"),
    ("Group", "group", "{:d}"),
    ("Accepted", "accepted", None),
]
#: Text columns: shown and saved, but not offered to the numeric range filter.
_TEXT_COLS = ("optimizer_message", "at_bound", "start", "qc", "overlap", "overlaps",
              "ambiguous", "at_limit", "flags", "se_note", "box_edge", "score_outlier",
              "model_pref", "occupancy_from")


class _SortItem(QTableWidgetItem):
    """Table cell that sorts by a stored numeric value, not its display text."""

    def __init__(self, text: str, sort_value: float) -> None:
        super().__init__(text)
        self._sort_value = sort_value

    def __lt__(self, other) -> bool:                       # noqa: D401 - Qt hook
        try:
            return self._sort_value < other._sort_value
        except Exception:
            return super().__lt__(other)


class ParticleFitTableWindow(QWidget):
    """Per-particle fit metrics for any averaging method. Modeless.

    Columns are **click-to-sort** (numeric-aware). Selecting a row and clicking
    *Show selected particle* (or double-clicking) calls ``on_show(orig_index)``
    with the particle's original index (stable across sorting).

    **Accepted is the single verdict on a particle**, and three things feed it:
    the fit's own outcome (the GoF gate), the range filter below the table
    (anything it excludes reads *no*), and a **double-click on the Accepted
    cell**, which is an explicit per-particle verdict overriding both. Toggling a
    row back to what the fit + filter already imply drops the manual verdict, so
    it follows the filter again. What the column shows is what *Save CSV* writes
    and what *Rebuild average* pools; *Re-run with these verdicts* (image
    methods, ``on_rerun(flags)``) runs the method again with it, so the
    particles accepted by hand also shape a learned reference."""

    def __init__(self, table, *, columns=None, header=None, min_gof=None,
                 on_show=None, on_rebuild=None, owner=None, provenance=None, summary=None,
                 on_split_half=None, on_rerun=None) -> None:
        super().__init__(None)
        self._rows = list(table)
        self._provenance = provenance           # run record, written beside a saved CSV
        self._on_split_half = on_split_half     # (accepted original indices) -> None
        self._on_rerun = on_rerun               # (effective verdict per row) -> None
        self._columns = list(columns) if columns else GEOM_COLS
        self._on_show = on_show
        self._on_rebuild = on_rebuild
        self._filters: dict = {}                # col_key -> (lo, hi) active ranges
        self._passing: set | None = None        # original indices passing the filters
        # the fit's own verdict, the user's explicit one, and the effective result
        self._base_accepted = {i: bool(r.get("accepted", True))
                               for i, r in enumerate(self._rows)}
        self._manual: dict = {}                 # orig index -> hand-set verdict
        self._accepted_by_index: dict = {}      # orig index -> effective verdict
        self._updating_region = False
        self.setWindowTitle("Particle fit table")
        self.setWindowFlags(Qt.WindowType.Window)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.resize(840, 640)
        root = QVBoxLayout(self)

        if header is None:
            header = f"{len(self._rows)} particle(s) fitted"
            if min_gof is not None:
                header += f"   (min GoF = {min_gof:g})"
        lbl = QLabel(header)
        lbl.setStyleSheet("font-weight:bold;")
        root.addWidget(lbl)

        # Live acceptance count: the header above is static context, this line
        # follows the filter and any hand-set verdicts.
        self._pass_label = QLabel("")
        self._pass_label.setStyleSheet("font-weight:bold; color:#1a7;")
        root.addWidget(self._pass_label)
        # Run summary (+ the model fit's population statistics), as computed for
        # the run's own verdicts; selectable so it can be copied.
        self._summary_label = QLabel(summary or "")
        self._summary_label.setWordWrap(True)
        self._summary_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._summary_label.setVisible(bool(summary))
        root.addWidget(self._summary_label)

        self._tbl = QTableWidget(len(self._rows), len(self._columns))
        self._tbl.setHorizontalHeaderLabels([c[0] for c in self._columns])
        self._tbl.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._tbl.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._tbl.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self._tbl.verticalHeader().setVisible(False)
        self._tbl.setSortingEnabled(True)
        self._tbl.itemDoubleClicked.connect(self._on_double_click)
        self._fill()
        root.addWidget(self._tbl, 1)

        # histogram + interactive range filter over the numeric fit columns
        self._filter_cols = [(label, key) for (label, key, _f) in self._columns
                             if key not in ("accepted", self._columns[0][1], *_TEXT_COLS)]
        if self._filter_cols:
            root.addWidget(self._build_filter_panel())

        btns = QHBoxLayout()
        save = QPushButton("Save CSV…")
        save.setToolTip("Write the table as CSV — the Accepted column exactly as "
                        "shown here, filter and hand-set verdicts included.")
        save.clicked.connect(self._save_csv)
        btns.addWidget(save)
        self._reset_acc = QPushButton("Reset hand-set")
        self._reset_acc.setToolTip("Drop every hand-set Accepted verdict, so all "
                                   "particles follow the fit and the filter again.")
        self._reset_acc.clicked.connect(self._reset_manual_accepted)
        btns.addWidget(self._reset_acc)
        if self._on_show is not None:
            show = QPushButton("Show selected particle")
            show.clicked.connect(self._activate)
            btns.addWidget(show)
        if self._on_split_half is not None:
            split = QPushButton("Split-half check")
            split.setToolTip(
                "Divide the accepted particles into two halves of whole overlap groups "
                "(particles that share localizations stay together) and average each "
                "half on its own: an overlay of the two half averages, their image "
                "agreement and (model fit) their medians. Descriptive, not a "
                "resolution certificate; unavailable with too few groups.")
            split.clicked.connect(
                lambda: self._on_split_half([i for i, ok in enumerate(self.accepted_flags())
                                             if ok]))
            btns.addWidget(split)
        if self._on_rerun is not None:
            rerun = QPushButton("Re-run with these verdicts")
            rerun.setToolTip(
                "Run this table's method again (with the dialog's current settings) on "
                "the Accepted column exactly as shown: every accepted particle takes part, "
                "even where an NPC check would keep it out (its flags say so), and every "
                "rejected one stays out, even where the current settings would accept it. "
                "Unlike 'Rebuild average', a learned reference is learned again, from "
                "exactly these particles. Particles without a usable point, and "
                "duplicates, always stay out. Refused once the particle list has changed.")
            rerun.clicked.connect(lambda: self._on_rerun(self.accepted_flags()))
            btns.addWidget(rerun)
        btns.addStretch(1)
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        btns.addWidget(close)
        root.addLayout(btns)
        if self._rows:
            self._tbl.selectRow(0)
        if self._filter_cols:
            self._draw_histogram()
        self._refresh_filter_state()

    def _fill(self) -> None:
        """Build the cells. The Accepted column + row colour are seeded from the
        fit's own verdict here and owned by ``_apply_accepted`` from then on."""
        self._tbl.setSortingEnabled(False)                 # insert then re-enable
        for r, row in enumerate(self._rows):
            accepted = bool(self._base_accepted.get(r, True))
            for c, (_lbl, key, fmt) in enumerate(self._columns):
                v = row.get(key)
                if key == "accepted":
                    text, sortk = ("yes" if accepted else "no"), (1.0 if accepted else 0.0)
                elif v is None or (isinstance(v, float) and not np.isfinite(v)):
                    text, sortk = "—", float("-inf")
                else:
                    try:
                        text = fmt.format(v)
                    except Exception:
                        text = str(v)
                    try:
                        sortk = float(v)
                    except Exception:
                        sortk = float("-inf")
                item = _SortItem(text, sortk)
                if c == 0:                                 # original index survives sorting
                    item.setData(Qt.ItemDataRole.UserRole, r)
                self._tbl.setItem(r, c, item)
        self._tbl.setSortingEnabled(True)

    # ------------------------------------------------------- accepted verdict
    def _auto_accepted(self, orig: int, keep) -> bool:
        """The verdict implied by the fit outcome plus the current range filter."""
        return bool(self._base_accepted.get(orig, True)) and bool(keep[orig])

    def accepted_flags(self) -> list:
        """Effective per-particle verdict, in original row order.

        A hand-set verdict wins; otherwise the fit's own outcome, minus anything
        the range filter excludes."""
        keep = self._passing_mask()
        return [bool(self._rows[i].get("converged", True)) and bool(self._rows[i].get("candidate_valid", True)) and
                (bool(self._manual[i]) if i in self._manual else self._auto_accepted(i, keep))
                for i in range(len(self._rows))]

    def _accepted_tip(self, orig: int, keep) -> str:
        if not self._rows[orig].get("candidate_valid", True):
            return "Invalid fit candidate; this particle cannot enter the average."
        if not self._rows[orig].get("converged", True):
            return "Optimizer did not converge; this candidate cannot enter the average."
        if orig in self._manual:
            why = "set by hand"
        elif not self._base_accepted.get(orig, True):
            why = "rejected by the fit"
        elif not keep[orig]:
            why = "excluded by the filter"
        else:
            why = "accepted by the fit"
        if self._rows[orig].get("aligned") is False:
            why += ("; no alignment in this run (no reference could be learned) — accept it "
                    "here and use 'Re-run with these verdicts'")
        return f"{why} — double-click to accept/reject this particle"

    def _apply_accepted(self) -> None:
        """Repaint the Accepted column and row colour from the effective verdict."""
        from PyQt6.QtGui import QColor
        keep = self._passing_mask()
        flags = self.accepted_flags()
        self._accepted_by_index = {i: f for i, f in enumerate(flags)}
        acc_col = next((c for c, (_l, k, _f) in enumerate(self._columns) if k == "accepted"), None)
        default = self.palette().text().color()
        grey = QColor("#aaaaaa")
        was_sorting = self._tbl.isSortingEnabled()
        self._tbl.setSortingEnabled(False)         # rows must not move mid-update
        try:
            for tr in range(self._tbl.rowCount()):
                it0 = self._tbl.item(tr, 0)
                if it0 is None:
                    continue
                orig = int(it0.data(Qt.ItemDataRole.UserRole))
                ok = bool(flags[orig]) if orig < len(flags) else True
                if acc_col is not None:
                    it = self._tbl.item(tr, acc_col)
                    if it is not None:
                        it.setText("yes" if ok else "no")
                        it._sort_value = 1.0 if ok else 0.0
                        it.setToolTip(self._accepted_tip(orig, keep))
                color = default if ok else grey
                for c in range(self._tbl.columnCount()):
                    it = self._tbl.item(tr, c)
                    if it is not None:
                        it.setForeground(color)
        finally:
            self._tbl.setSortingEnabled(was_sorting)
        self._update_accepted_label(flags, keep)

    def _update_accepted_label(self, flags, keep) -> None:
        total = len(self._rows)
        n_acc = sum(1 for f in flags if f)
        n_filtered = sum(1 for i in range(total) if i not in self._manual
                         and self._base_accepted.get(i, True) and not keep[i])
        notes = []
        if n_filtered:
            notes.append(f"{n_filtered} excluded by the filter")
        if self._manual:
            notes.append(f"{len(self._manual)} set by hand")
        text = f"{n_acc} / {total} particle(s) accepted"
        if notes:
            text += "   (" + ", ".join(notes) + ")"
        self._pass_label.setText(text)
        self._reset_acc.setEnabled(bool(self._manual))

    def _on_double_click(self, item) -> None:
        """Double-click: toggle the Accepted cell, inspect the particle elsewhere."""
        if (item is not None and 0 <= item.column() < len(self._columns)
                and self._columns[item.column()][1] == "accepted"):
            self._toggle_accepted(item.row())
            return
        self._activate()

    def _toggle_accepted(self, view_row: int) -> None:
        it0 = self._tbl.item(view_row, 0)
        if it0 is None:
            return
        orig = int(it0.data(Qt.ItemDataRole.UserRole))
        if not self._rows[orig].get("converged", True) or not self._rows[orig].get("candidate_valid", True):
            return
        new = not self._accepted_by_index.get(orig, True)
        if new == self._auto_accepted(orig, self._passing_mask()):
            self._manual.pop(orig, None)           # back in step with the filter
        else:
            self._manual[orig] = new
        self._apply_accepted()

    def _reset_manual_accepted(self) -> None:
        if not self._manual:
            return
        self._manual.clear()
        self._apply_accepted()

    def _activate(self, *_a) -> None:
        if self._on_show is None:
            return
        r = self._tbl.currentRow()
        if r < 0:
            return
        it = self._tbl.item(r, 0)
        orig = it.data(Qt.ItemDataRole.UserRole) if it is not None else None
        if orig is not None:
            self._on_show(int(orig))

    def _save_csv(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save fit table", "particle_fit_table.csv",
                                              "CSV (*.csv);;All files (*)")
        if not path:
            return
        if not path.lower().endswith(".csv"):
            path += ".csv"
        self.write_csv(path)

    def write_csv(self, path) -> None:
        """The table as shown (effective Accepted column) to *path*, and the run
        record, when there is one, to ``<path>.run.json`` beside it."""
        import csv
        import json
        keys = [c[1] for c in self._columns]
        flags = self.accepted_flags()              # filter + hand-set verdicts included
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([c[0] for c in self._columns])
            for i, row in enumerate(self._rows):
                writer.writerow([flags[i] if k == "accepted" else row.get(k) for k in keys])
        if self._provenance:
            record = {**self._provenance,
                      "table_accepted": [i + 1 for i, ok in enumerate(flags) if ok]}
            Path(f"{path}.run.json").write_text(
                json.dumps(pa.json_ready(record), indent=1) + "\n", encoding="utf-8")

    # ------------------------------------------------- histogram / range filter
    def _build_filter_panel(self):
        import pyqtgraph as pg
        from PyQt6.QtWidgets import QGroupBox

        box = QGroupBox("Filter particles by fit value (drag the green range; combine across columns)")
        v = QVBoxLayout(box)
        row = QHBoxLayout()
        row.addWidget(QLabel("Histogram of:"))
        self._hist_col = QComboBox()
        for label, key in self._filter_cols:
            self._hist_col.addItem(label, key)
        self._hist_col.currentIndexChanged.connect(self._draw_histogram)
        row.addWidget(self._hist_col, 1)
        v.addLayout(row)

        self._hist_plot = pg.PlotWidget()
        self._hist_plot.setBackground("w")
        self._hist_plot.setMaximumHeight(160)
        self._hist_plot.setLabel("left", "count")
        self._hist_curve = None
        self._region = pg.LinearRegionItem(brush=pg.mkBrush(60, 170, 90, 60),
                                           pen=pg.mkPen(40, 130, 70, 220))
        self._region.setZValue(10)
        self._region.sigRegionChanged.connect(self._on_region_changed)
        self._hist_plot.addItem(self._region)
        v.addWidget(self._hist_plot)

        crow = QHBoxLayout()
        crow.addStretch(1)
        clear = QPushButton("Clear filters")
        clear.clicked.connect(self._clear_filters)
        crow.addWidget(clear)
        if self._on_rebuild is not None:
            reb = QPushButton("Rebuild average from accepted")
            reb.setToolTip("Re-pool only the accepted particles into a new averaged "
                           "view. Cheap — reuses the per-particle transforms; no re-fit.")
            reb.clicked.connect(self._do_rebuild)
            crow.addWidget(reb)
        v.addLayout(crow)
        return box

    def _column_values(self, key) -> np.ndarray:
        return np.array([_num(r.get(key)) for r in self._rows], dtype=float)

    def _draw_histogram(self, *_a) -> None:
        import pyqtgraph as pg
        key = self._hist_col.currentData()
        vals = self._column_values(key)
        finite = vals[np.isfinite(vals)]
        if self._hist_curve is not None:
            self._hist_plot.removeItem(self._hist_curve)
            self._hist_curve = None
        if finite.size == 0:
            return
        lo, hi = float(finite.min()), float(finite.max())
        if hi <= lo:
            hi = lo + 1.0
        nb = int(min(30, max(5, round(np.sqrt(finite.size)))))
        counts, edges = np.histogram(finite, bins=nb, range=(lo, hi))
        self._hist_curve = pg.PlotCurveItem(
            edges, counts, stepMode=True, fillLevel=0,
            brush=pg.mkBrush(120, 120, 120, 150), pen=pg.mkPen(80, 80, 80))
        self._hist_plot.addItem(self._hist_curve)
        self._updating_region = True                       # programmatic → don't record
        self._region.setBounds([lo, hi])
        self._region.setRegion(list(self._filters.get(key, (lo, hi))))
        self._updating_region = False
        self._hist_plot.setXRange(lo, hi, padding=0.03)

    def _on_region_changed(self, *_a) -> None:
        if self._updating_region:
            return
        key = self._hist_col.currentData()
        lo, hi = (float(x) for x in self._region.getRegion())
        finite = self._column_values(key)
        finite = finite[np.isfinite(finite)]
        # A range spanning the whole data extent = no filter on this column.
        if finite.size and lo <= finite.min() + 1e-9 and hi >= finite.max() - 1e-9:
            self._filters.pop(key, None)
        else:
            self._filters[key] = (lo, hi)
        self._refresh_filter_state()

    def _clear_filters(self) -> None:
        self._filters.clear()
        self._draw_histogram()
        self._refresh_filter_state()

    def _passing_mask(self) -> np.ndarray:
        keep = np.ones(len(self._rows), dtype=bool)
        for key, (lo, hi) in self._filters.items():
            vals = self._column_values(key)
            with np.errstate(invalid="ignore"):
                keep &= np.isfinite(vals) & (vals >= lo) & (vals <= hi)
        return keep

    def _refresh_filter_state(self) -> None:
        """The filter changed: it feeds the Accepted column, which owns the display."""
        self._passing = set(int(i) for i in np.nonzero(self._passing_mask())[0])
        self._apply_accepted()

    def _do_rebuild(self) -> None:
        if self._on_rebuild is None:
            return
        self._on_rebuild([i for i, ok in enumerate(self.accepted_flags()) if ok])


def _num(v) -> float:
    """Coerce a table cell to float; non-numeric / missing → NaN (excluded by filters)."""
    try:
        f = float(v)
        return f if np.isfinite(f) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _has_z(arr) -> bool:
    a = np.asarray(arr)
    return a.ndim == 2 and a.shape[1] > 2 and float(np.ptp(a[:, 2])) > 1e-6


def _as_xyz(arr) -> np.ndarray:
    a = np.asarray(arr, float)
    if a.ndim != 2 or a.shape[0] == 0:
        return np.empty((0, 3))
    return a[:, :3] if a.shape[1] >= 3 else np.column_stack([a[:, :2], np.zeros(a.shape[0])])


def _decimate(arr, n: int) -> np.ndarray:
    a = np.asarray(arr, float)
    if a.shape[0] <= n:
        return a
    return a[np.linspace(0, a.shape[0] - 1, n).astype(int)]
