"""
"Show Beads Drift" dialog for the MSR reader.

One tab per dataset; each tab lists the MBM beads as rows of five plots
(Y–X, X–t, Y–t, Z–t, PMT signal–t). Points are colored by **time** (blue→red)
so the drift trajectory's dynamics are visible; a horizontal color bar shows
the mapping. All plot panels use a white background, all time axes are linked,
and each plotted quantity has one shared range per dataset.

Per-bead checkboxes mark beads for alignment, **linked across datasets by gri-ID**
(the same physical bead) with logical-AND semantics. *Common* beads (present in
every dataset — the ones an alignment can actually use) are checked by default
and shown in bold. *Apply* commits the selection and closes.
"""

from __future__ import annotations

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QLinearGradient, QPainter
from PyQt6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from minflux_viewer.ui.plots.plot_format import apply_spatial_y_direction

# rainbow time colormap: blue → cyan → green → yellow → orange → red
_CMAP_POS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
_CMAP_RGB = [(0, 0, 255), (0, 255, 255), (0, 255, 0), (255, 255, 0), (255, 165, 0), (255, 0, 0)]
_COL_TITLES = ("Y (nm) vs X (nm)", "X (nm) vs time (sec)",
               "Y (nm) vs time (sec)", "Z (nm) vs time (sec)",
               "PMT signal (str) vs time (sec)")
#: (x source index, y index); x index None => time axis
_PLOT_KEYS = ((0, 1), (None, 0), (None, 1), (None, 2), (None, "str"))
_MAX_PTS = 600                # display cap per bead (keeps the dialog snappy)
# Sub-plot size — ~75% of the original (168×210) so more beads fit vertically
# (beads are stacked as rows).
_SUBPLOT_H = 126
_SUBPLOT_W = 158
_ROW_HEIGHT = _SUBPLOT_H + 12     # subplot + grid vertical spacing per bead row
_DIALOG_CHROME = 320              # instructions + colorbar + headers + buttons + margins

#: axis key -> label; keys 0/1/2 = X/Y/Z columns, "t" = time
_AXIS_LABEL = {0: "X (nm)", 1: "Y (nm)", 2: "Z (nm)",
               "t": "time (sec)", "str": "PMT signal (str)"}


def _fmt_axis_value(key, value: float) -> str:
    """`X (nm): 33.7` for nm axes, `time (sec): 1137` for the time axis."""
    return f"{_AXIS_LABEL[key]}: {value:.{0 if key == 't' else 1}f}"


def _point_tip(x, y, data) -> str:
    """ScatterPlotItem hover tip — the per-spot string we stashed in ``data``."""
    return str(data)


def _build_point_tips(idxs, axis_vals: dict, xi, yi) -> list[str]:
    """Per-point hover strings with the spatial/time values not on the axes.

    Positional plots retain the original two-value tips. The PMT-vs-time plot
    shows all three spatial coordinates for the selected PMT sample.
    """
    if yi == "str":
        hidden = (0, 1, 2)
        return [f"{int(idxs[j])}: " + "; ".join(
            _fmt_axis_value(key, axis_vals[key][j]) for key in hidden)
            for j in range(len(idxs))]
    shown = {xi, yi} if xi is not None else {"t", yi}
    k1, k2 = [k for k in (0, 1, 2, "t") if k not in shown]
    a1, a2 = axis_vals[k1], axis_vals[k2]
    return [f"{int(idxs[j])}: {_fmt_axis_value(k1, a1[j])}; {_fmt_axis_value(k2, a2[j])}"
            for j in range(len(idxs))]


def _time_cmap():
    import pyqtgraph as pg
    return pg.ColorMap(_CMAP_POS, [(r, g, b, 255) for r, g, b in _CMAP_RGB])


def _subsample(n: int) -> np.ndarray | slice:
    if n <= _MAX_PTS:
        return slice(None)
    return np.linspace(0, n - 1, _MAX_PTS).astype(int)


def _nice_time_ticks(lo: float, hi: float, target: int = 4) -> list[float]:
    """A handful of round tick values inside [lo, hi] (e.g. 0,1000,2000,3000)."""
    span = hi - lo
    if not np.isfinite(span) or span <= 0:
        return [lo]
    raw = span / max(target, 1)
    mag = 10.0 ** np.floor(np.log10(raw))
    norm = raw / mag
    step = (1 if norm < 1.5 else 2 if norm < 3 else 5 if norm < 7 else 10) * mag
    first = np.ceil(lo / step) * step
    ticks: list[float] = []
    v = first
    while v <= hi + step * 1e-6:
        ticks.append(round(float(v), 6))
        v += step
    return ticks or [lo]


class _TimeColorBar(QWidget):
    """Horizontal begin→end color legend for the time mapping, with a second
    ruler underneath showing the actual acquisition time the colors map to."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        from PyQt6.QtWidgets import QSizePolicy
        self.setFixedHeight(48)
        self.setMinimumWidth(420)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._t_lo = 0.0
        self._t_hi = 0.0          # hi <= lo => ruler hidden (no time range yet)

    def set_time_range(self, t_lo: float, t_hi: float) -> None:
        self._t_lo, self._t_hi = float(t_lo), float(t_hi)
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        fm = p.fontMetrics()
        w = self.width()
        bar_y0, bar_h = 4, 16
        bar_x0 = max(78, fm.horizontalAdvance("time begin") + 10)
        bar_x1 = w - 50                                   # right margin for "end" / "(sec)"
        base = bar_y0 + bar_h - 3                         # text baseline aligned to the bar

        # flanking labels: "time begin  [====gradient====]  end"
        p.setPen(QColor(40, 40, 40))
        p.drawText(bar_x0 - 4 - fm.horizontalAdvance("time begin"), base, "time begin")
        grad = QLinearGradient(bar_x0, 0, bar_x1, 0)
        for pos, (r, g, b) in zip(_CMAP_POS, _CMAP_RGB):
            grad.setColorAt(pos, QColor(r, g, b))
        p.fillRect(bar_x0, bar_y0, bar_x1 - bar_x0, bar_h, grad)
        p.setPen(QColor(120, 120, 120))
        p.drawRect(bar_x0, bar_y0, bar_x1 - bar_x0, bar_h)
        p.setPen(QColor(40, 40, 40))
        p.drawText(bar_x1 + 5, base, "end")

        if self._t_hi <= self._t_lo:
            return
        # second ruler: axis line + a few round ticks under the gradient
        line_y = bar_y0 + bar_h + 6
        lbl_base = line_y + 4 + fm.ascent() + 1
        span = self._t_hi - self._t_lo
        p.setPen(QColor(90, 90, 90))
        p.drawLine(bar_x0, line_y, bar_x1, line_y)
        for v in _nice_time_ticks(self._t_lo, self._t_hi):
            x = int(round(bar_x0 + (v - self._t_lo) / span * (bar_x1 - bar_x0)))
            p.drawLine(x, line_y, x, line_y + 4)
            txt = f"{v:g}"
            p.drawText(x - fm.horizontalAdvance(txt) // 2, lbl_base, txt)
        p.drawText(bar_x1 + 5, lbl_base, "(sec)")


class BeadsDriftDialog(QDialog):
    """Inspect per-bead drift and select beads for alignment.

    ``info_mode`` turns it into a **read-only view** of the drift, for embedding
    in the MBM-info window: the per-bead selection checkboxes and the
    Reset/Apply/Cancel box are hidden, because there is no alignment for a
    selection to feed.  The plots are identical.
    """

    def __init__(self, datasets: list[dict], *, unchecked_gris=None, parent=None,
                 info_mode: bool = False, drift_correction=None,
                 prefs: dict | None = None, embedded=False, apply_selection=None) -> None:
        super().__init__(parent)
        self._info_mode = bool(info_mode)
        self._embedded = embedded
        self._initial_unchecked = set(unchecked_gris or ())
        self._prefs = prefs or {}
        # Callback(selected_gris) run by the "Drift correction..." button. The
        # dialog only knows the bead traces it plots; the owner holds the mfx
        # arrays the correction rewrites, so it owns the action.
        self._drift_correction = drift_correction
        self.setWindowTitle(
            "Bead drift" if self._info_mode else "Beads drift — manual selection")
        self.setModal(False)
        self.setWindowModality(Qt.WindowModality.NonModal)

        self._datasets = datasets or []
        n_ds = len(self._datasets)

        # Size the dialog to the bead count: tall when many beads (capped at 95%
        # of the screen height, so nothing is hidden — the plot grid scrolls),
        # compact when only a few beads. Width fits the five sub-plots + labels.
        self.setMinimumSize(1080, 360)
        self.resize(*self._initial_size())

        # gri -> 1-based dataset numbers it appears in; "common" = in all datasets.
        self._gri_to_ds: dict[int, list[int]] = {}
        for i, d in enumerate(self._datasets, start=1):
            for b in d["beads"]:
                self._gri_to_ds.setdefault(b["gri"], []).append(i)
        all_gris = set(self._gri_to_ds)
        self._common_gris = {g for g, ds in self._gri_to_ds.items() if len(ds) == n_ds}

        # Default checked = common beads (those an alignment can use); a passed
        # selection (a prior Apply) overrides the default.
        if unchecked_gris is None:
            self._gri_checked = {g: (g in self._common_gris) for g in all_gris}
        else:
            unchecked = set(unchecked_gris)
            self._gri_checked = {g: (g not in unchecked) for g in all_gris}
        self._checkboxes: dict[int, list[QCheckBox]] = {g: [] for g in all_gris}
        self._built: set[int] = set()
        self._syncing = False
        # (plot, x_range, y_range) for resetting interactive zoom/pan to defaults.
        self._plots: list[tuple] = []

        root = QVBoxLayout(self)
        lines = (
            "Drift of each beam-monitoring (MBM) fiducial bead over the acquisition, "
            "colored by time (blue → red). Positions are re-zeroed to each bead's "
            "median, so the plots show excursion, not stage position.",
        ) if self._info_mode else (
            ("Inspect drift and choose the working bead subset; recorded-used defaults are shown above." if embedded else
             "Check bead drift and select beads for alignment; by default all common beads will be used."),
            "Uncheck a bead to exclude it — the selection is linked across datasets by bead ID.",
            "Minimum matched beads: 2 (translational XYZ), 3 (also rigid XY + translational Z), 4 (full rigid XYZ).",
            ("Click <b>Use selected beads</b> to remember the subset; preview and apply corrections separately." if embedded else
             "When finished, click <b>Apply</b> to update the bead selection."),
        )
        for line in lines:
            lbl = QLabel(line)
            lbl.setWordWrap(True)
            root.addWidget(lbl)

        self._selection_label = QLabel("")
        self._selection_label.setWordWrap(True)
        self._selection_label.setStyleSheet("color: #1a6; font-weight: bold;")
        # The line counts beads "selected for alignment" — meaningless read-only.
        self._selection_label.setVisible(not self._info_mode)
        root.addWidget(self._selection_label)

        cbar_row = QHBoxLayout()
        self._cbar = _TimeColorBar()
        cbar_row.addWidget(self._cbar, 1)
        root.addLayout(cbar_row)

        from PyQt6.QtWidgets import QTabWidget
        self._tabs = QTabWidget()
        for d in self._datasets:
            placeholder = QWidget()
            QVBoxLayout(placeholder)
            self._tabs.addTab(placeholder, d["name"])
        self._tabs.currentChanged.connect(self._on_tab_changed)
        root.addWidget(self._tabs, 1)

        if self._info_mode:
            # Read-only: Reset restores the plot views only (there is no selection
            # to reset), and Apply/Cancel would commit a selection nothing reads.
            buttons = QDialogButtonBox()
            reset_btn = buttons.addButton("Reset views", QDialogButtonBox.ButtonRole.ResetRole)
            reset_btn.setToolTip("Restore every plot to its default zoom and pan.")
            reset_btn.clicked.connect(self._reset)
            root.addWidget(buttons)
        else:
            buttons = QDialogButtonBox()
            reset_btn = buttons.addButton("Reset", QDialogButtonBox.ButtonRole.ResetRole)
            reset_btn.setToolTip(
                "Reset to the default selection (common beads checked, single-dataset "
                "beads unchecked) and restore all plot views.")
            reset_btn.clicked.connect(self._reset)
            self._drift_btn = buttons.addButton(
                "Drift correction with selected beads",
                QDialogButtonBox.ButtonRole.ActionRole)
            self._drift_btn.setToolTip(
                "Recompute the drift from the checked beads alone and preview it.\n"
                "Corrected positions are the uncorrected 'lnc' minus that drift;\n"
                "nothing is written until you confirm in the preview.")
            self._drift_btn.clicked.connect(self._run_drift_correction)
            if self._drift_correction is None:
                self._drift_btn.setEnabled(False)
                self._drift_btn.setToolTip(
                    "Drift correction is only available from the MSR reader, "
                    "which holds the localization data this would rewrite.")
            apply_btn = buttons.addButton("Apply", QDialogButtonBox.ButtonRole.AcceptRole)
            apply_btn.setToolTip("Use the checked beads for alignment and close.")
            cancel_btn = buttons.addButton("Cancel", QDialogButtonBox.ButtonRole.RejectRole)
            assert apply_btn is not None and cancel_btn is not None
            if embedded:
                self._drift_btn.hide()
                apply_btn.setText("Use selected beads")
                apply_btn.clicked.connect(lambda: apply_selection(self.unchecked_gris()) if apply_selection else None)
                cancel_btn.hide()
            else:
                apply_btn.clicked.connect(self.accept)
            cancel_btn.clicked.connect(self.reject)
            root.addWidget(buttons)

        self._update_selection_line()
        if self._datasets:
            self._build_tab(0)
            self._update_colorbar_range(0)

    # ------------------------------------------------------------------
    def _initial_size(self) -> tuple[int, int]:
        """(width, height): height grows with the tallest dataset's bead count
        (rows are stacked vertically), capped at 95% of the available screen
        height so the dialog is never taller than the screen — the plot grid
        scrolls instead. A few beads → a compact dialog."""
        from PyQt6.QtWidgets import QApplication

        max_beads = max((len(d.get("beads", [])) for d in self._datasets), default=1)
        max_beads = max(int(max_beads), 1)
        desired_h = _DIALOG_CHROME + max_beads * _ROW_HEIGHT
        screen = self.screen() or QApplication.primaryScreen()
        avail = screen.availableGeometry() if screen is not None else None
        cap_h = int(avail.height() * 0.95) if avail is not None else 1000
        height = max(min(desired_h, cap_h), 460)
        width = 1160 if avail is None else min(1160, int(avail.width() * 0.95))
        return width, height

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().showEvent(event)
        # After the frame geometry is known, make sure a tall dialog stays fully
        # on-screen (title bar + buttons visible), capping to the available area.
        if not getattr(self, "_positioned", False):
            self._positioned = True
            try:
                from minflux_viewer.ui.common.modeless import ensure_on_screen
                ensure_on_screen(self, self.parent())
            except Exception:
                pass

    def _on_tab_changed(self, index: int) -> None:
        self._build_tab(index)
        self._update_colorbar_range(index)

    def _update_colorbar_range(self, index: int) -> None:
        """Point the color-bar's second ruler at the shown dataset's time span."""
        if not (0 <= index < len(self._datasets)):
            return
        beads = self._datasets[index]["beads"]
        times = [b["tim_s"] for b in beads if len(b["tim_s"])]
        if not times:
            self._cbar.set_time_range(0.0, 0.0)
            return
        t = np.concatenate(times)
        lo, hi = float(np.min(t)), float(np.max(t))
        self._cbar.set_time_range(lo, hi if hi > lo else lo + 1.0)

    @staticmethod
    def _dataset_ranges(beads: list[dict]) -> dict:
        def rng(arrays):
            chunks = [np.asarray(a, dtype=float).ravel() for a in arrays
                      if a is not None and np.asarray(a).size]
            if not chunks:
                return (0.0, 1.0)
            values = np.concatenate(chunks)
            values = values[np.isfinite(values)]
            if not values.size:
                return (0.0, 1.0)
            lo, hi = float(np.min(values)), float(np.max(values))
            return (lo, hi if hi > lo else lo + 1.0)

        return {
            "x": rng([b["xyz_nm"][:, 0] for b in beads]),
            "y": rng([b["xyz_nm"][:, 1] for b in beads]),
            "z": rng([b["xyz_nm"][:, 2] for b in beads]),
            "t": rng([b["tim_s"] for b in beads]),
            "str": rng([b.get("pmt_signal") for b in beads]),
        }

    def _build_tab(self, index: int) -> None:
        if index in self._built or not (0 <= index < len(self._datasets)):
            return
        self._built.add(index)
        import pyqtgraph as pg

        beads = self._datasets[index]["beads"]
        ranges = self._dataset_ranges(beads)
        cmap = _time_cmap()
        t_lo, t_hi = ranges["t"]
        y_range_for = {0: ranges["x"], 1: ranges["y"], 2: ranges["z"],
                       "str": ranges["str"]}

        page = self._tabs.widget(index)
        old = page.layout()
        if old is not None:
            QWidget().setLayout(old)
        outer = QVBoxLayout(page)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        grid = QGridLayout(inner)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(10)

        grid.addWidget(QLabel("<b>bead</b>"), 0, 0, 1, 2)
        show_checks = not self._info_mode
        for c, title in enumerate(_COL_TITLES):
            head = QLabel(f"<b>{title}</b>")
            head.setAlignment(Qt.AlignmentFlag.AlignCenter)
            grid.addWidget(head, 0, 2 + c)

        time_x_master = None
        pmt_y_master = None
        for r, bead in enumerate(beads, start=1):
            gri = bead["gri"]
            common = gri in self._common_gris

            # Built even when hidden, so the linked-selection bookkeeping
            # (_checkboxes / _on_toggle / _reset) stays uniform across modes.
            cb = QCheckBox()
            cb.setChecked(self._gri_checked.get(gri, True))
            cb.setToolTip("uncheck to remove this bead from alignment computation")
            cb.toggled.connect(lambda checked, g=gri: self._on_toggle(g, checked))
            self._checkboxes[gri].append(cb)
            if show_checks:
                grid.addWidget(cb, r, 0, Qt.AlignmentFlag.AlignTop)

            gri_txt = f"<b>{gri}</b>" if common else str(gri)
            ds_txt = ", ".join(str(i) for i in self._gri_to_ds.get(gri, []))
            lbl = QLabel(f"{gri_txt}<br>({bead['rid']})<br>"
                         f"<span style='color:#888'>dataset: {ds_txt}</span>")
            lbl.setTextFormat(Qt.TextFormat.RichText)
            grid.addWidget(lbl, r, 1, Qt.AlignmentFlag.AlignTop)

            xyz = bead["xyz_nm"]
            tim = bead["tim_s"]
            pmt = bead.get("pmt_signal")
            if pmt is None or len(pmt) != len(tim):
                pmt = np.full(len(tim), np.nan, dtype=float)
            sel = _subsample(len(tim))
            idxs = np.arange(len(tim))[sel]      # original sequence index per shown point
            xs, ys, zs, ts = xyz[sel, 0], xyz[sel, 1], xyz[sel, 2], tim[sel]
            pmt_s = np.asarray(pmt, dtype=float)[sel]
            cols = {0: xs, 1: ys, 2: zs, "str": pmt_s}
            axis_vals = {0: xs, 1: ys, 2: zs, "t": ts, "str": pmt_s}
            span = (t_hi - t_lo) or 1.0
            rgba = cmap.map(np.clip((ts - t_lo) / span, 0, 1), mode="byte")
            brushes = [pg.mkBrush(int(a), int(b_), int(c_), int(d_)) for a, b_, c_, d_ in rgba]

            for c, (xi, yi) in enumerate(_PLOT_KEYS):
                xdata = cols[xi] if xi is not None else ts
                ydata = cols[yi]
                # Hover datatip: positional plots show the two axes not plotted;
                # the PMT plot shows the three spatial coordinates.
                tips = _build_point_tips(idxs, axis_vals, xi, yi)
                plot = pg.PlotWidget()
                plot.setBackground("w")
                plot.setFixedHeight(_SUBPLOT_H)
                plot.setMinimumWidth(_SUBPLOT_W)
                plot.showGrid(x=True, y=True, alpha=0.22)
                for axis_name in ("left", "bottom"):
                    axis = plot.getPlotItem().getAxis(axis_name)
                    axis.setPen(pg.mkPen(75, 75, 75))
                    axis.setTextPen(pg.mkPen(45, 45, 45))
                valid = np.isfinite(xdata) & np.isfinite(ydata)
                if np.any(valid):
                    plot.plot(xdata, ydata, pen=pg.mkPen((80, 80, 80, 150), width=1))
                    keep = np.flatnonzero(valid)
                    plot.addItem(pg.ScatterPlotItem(
                        x=xdata[valid], y=ydata[valid], size=5, pen=None,
                        brush=[brushes[j] for j in keep],
                        data=[tips[j] for j in keep], hoverable=True, hoverSize=9,
                        hoverPen=pg.mkPen(20, 20, 20, 220), tip=_point_tip))
                # shared axis limits per plot-type within the dataset
                x_rng = ranges["x"] if xi == 0 else ranges["t"]
                y_rng = y_range_for[yi]
                plot.setXRange(*x_rng, padding=0.06)
                plot.setYRange(*y_rng, padding=0.06)
                apply_spatial_y_direction(
                    plot,
                    vertical_coordinate="Y" if yi == 1 else "",
                    prefs=self._prefs,
                    preference_key="scatter_xy_origin",
                )
                if yi == "str" and not np.any(valid):
                    note = pg.TextItem("not recorded", color=(100, 100, 100),
                                       anchor=(0.5, 0.5))
                    note.setPos((x_rng[0] + x_rng[1]) / 2.0,
                                (y_rng[0] + y_rng[1]) / 2.0)
                    plot.addItem(note)
                if xi == 0:                       # Y vs X — equal nm scale
                    plot.getPlotItem().setAspectLocked(True)
                elif time_x_master is None:
                    time_x_master = plot
                else:
                    plot.setXLink(time_x_master)
                if yi == "str":
                    if pmt_y_master is None:
                        pmt_y_master = plot
                    else:
                        plot.setYLink(pmt_y_master)
                self._plots.append((plot, x_rng, y_rng))
                grid.addWidget(plot, r, 2 + c)

        scroll.setWidget(inner)
        outer.addWidget(scroll)

    # ------------------------------------------------------------------
    def _on_toggle(self, gri: int, checked: bool) -> None:
        if self._syncing:
            return
        self._gri_checked[gri] = bool(checked)
        self._syncing = True
        for cb in self._checkboxes.get(gri, []):
            if cb.isChecked() != checked:
                cb.setChecked(checked)
        self._syncing = False
        self._update_selection_line()

    def _reset(self) -> None:
        """Restore the default bead selection (common checked, single-dataset
        unchecked) and reset every plot's view to its shared default range."""
        self._syncing = True
        for gri in self._gri_checked:
            default = gri not in self._initial_unchecked if self._embedded else gri in self._common_gris
            self._gri_checked[gri] = default
            for cb in self._checkboxes.get(gri, []):
                if cb.isChecked() != default:
                    cb.setChecked(default)
        self._syncing = False
        self._update_selection_line()
        for plot, x_rng, y_rng in self._plots:
            try:
                plot.setXRange(*x_rng, padding=0.06)
                plot.setYRange(*y_rng, padding=0.06)
            except Exception:
                pass

    def _update_selection_line(self) -> None:
        sel = sorted(self.selected_gris())
        ids = ", ".join(str(g) for g in sel) if sel else "(none)"
        self._selection_label.setText(f"Selected bead IDs: {ids}  —  {len(sel)} bead(s)")
        btn = getattr(self, "_drift_btn", None)
        if btn is not None and self._drift_correction is not None:
            # One bead defines a drift trace perfectly well (it is just noisier);
            # zero does not.
            btn.setEnabled(bool(sel))

    def _run_drift_correction(self) -> None:
        """Hand the current selection to the owner's drift-correction flow.

        This dialog stays open: the correction is a separate decision made in the
        preview, and the user will often want to come back and try another set.
        """
        selected = sorted(self.selected_gris())
        if not selected or self._drift_correction is None:
            return
        self._drift_correction(selected)

    # ------------------------------------------------------------------
    def selected_gris(self) -> set[int]:
        """gri-IDs of the beads that remain checked (the alignment subset)."""
        return {g for g, on in self._gri_checked.items() if on}

    def unchecked_gris(self) -> set[int]:
        return {g for g, on in self._gri_checked.items() if not on}

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        """Retire this window's pyqtgraph plots before Qt deletes them."""
        from minflux_viewer.ui.common.qt_lifecycle import dispose_plot_widgets

        dispose_plot_widgets(self)
        super().closeEvent(event)
