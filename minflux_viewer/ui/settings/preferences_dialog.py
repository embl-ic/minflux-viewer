"""
minflux_viewer.ui.settings.preferences_dialog
=====================================
Preferences dialog — Edit → Preferences (always the last item).

The dialog uses a left category browser with search and a stacked content
panel on the right. This is easier to extend than a growing row of tabs while
keeping the existing preference storage unchanged.

Changes are applied to ``AppState.prefs`` in memory when the user presses
**OK**; ``AppState.save_prefs()`` persists the result to ``QSettings``
just like any other pref write. The dialog never touches the filesystem
until OK.

Buttons
-------
* **Reset**   — restore defaults for the currently visible tab only
* **Cancel**  — discard edits
* **OK**      — apply edits, save, close
"""

from __future__ import annotations

import copy
from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QKeySequenceEdit,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QStackedWidget,
    QTableWidget,
    QVBoxLayout,
    QWidget,
)

from minflux_viewer.colors import DEFAULT_COLOR_PREFS, normalize_color_preferences
from minflux_viewer.core import formats as _formats
from minflux_viewer.core.app_state import DEFAULT_PREFS, AppState, merge_pref_changes
from minflux_viewer.core.attributes import aggregation_description
from minflux_viewer.core.iteration import POOL_KEYS
from minflux_viewer.msr.descriptions import describe_path
from minflux_viewer.ui.dialogs import save_dialog as _save_dialog
from minflux_viewer.ui.rendering.precision_render import (
    RENDER_METHOD_DEFAULT,
    RENDER_METHOD_LABELS,
    RENDER_METHOD_PREFERENCE_ORDER,
    RENDER_METHOD_TIPS,
)
from minflux_viewer.ui.widgets.color_button import (
    ColorSwatchButton,
    choose_rgba,
    custom_palette_rgba,
    sync_custom_palette,
)

# ---------------------------------------------------------------------------
# Static option lists — match the Plot tab screenshot
# ---------------------------------------------------------------------------

_RENDER_CMAPS = [
    "Hot", "Jet", "HiLo", "Glasbey", "Viridis", "Inferno", "Gray",
]

_SCATTER_CMAPS = ["glasbey", "jet", "HiLo", "hot", "viridis", "inferno", "gray"]

_SCATTER_COLOR_BY_OPTIONS = ["tid", "efo", "cfr", "dcr", "den", "vld", "itr", "eco", "ecc"]

_OVERLAY_ORDINALS = ["1st", "2nd", "3rd", "4th", "5th", "6th"]

# Histogram Plot > "show trace value(s)": (stored aggregation mode, checkbox
# label). The stored mode keeps its "trace " prefix — that is what the
# histogram's "As" dropdown and the saved per-dataset view state use — while the
# checkbox drops it, since the row label already says "trace".
_HIST_TRACE_VALUES = [
    ("trace mean", "mean"),
    ("trace median", "median"),
    ("trace min", "min"),
    ("trace max", "max"),
    ("trace 1st", "1st"),
    ("trace last", "last"),
    ("trace stdev", "stdev"),
    ("trace range", "range"),
]

# Histogram Plot > "show all iteration value(s)": pooled modes offered in the
# histogram's "Iter" dropdown (keys from core.iteration.POOL_KEYS).
_HIST_ITER_TOOLTIPS = {
    "flatten": "all [flatten] — every iteration's rows pooled into one series.",
    "stacked": "all [stacked] — one colored series per iteration, with a legend.",
    "sum": "all [sum] — each localization's iterations summed to one value.",
    "average": "all [average] — each localization's iterations averaged to one value.",
}

_XY_ORIGIN_OPTIONS = [
    ("origin at top left (Y increase downward)", "top_left"),
    ("origin at bottom left (Y increase upward)", "bottom_left"),
]

# Save/Export — file formats offered (Preferences > Data, and the Save dialog).
# From the one registry, in its order. Formats whose
# writer is kept but whose menu entry was withdrawn (``offered=False``) must not
# appear: ticking one here could not put it back in any menu.
_EXPORT_FORMATS = [(spec.extensions[0], spec.key)
                   for spec in _formats.offered_save_formats()]

#: How the Preferences page groups the offered formats: one row per
#: recommendation. Zarr has its own row as the application format.
_EXPORT_FORMAT_ROWS = (("zarr",), ("mat", "npy"), ("json", "csv"))
#: Preferences is the one place that spells out the storage library and the
#: vendor; the menus keep the shorter names.
_PREF_FORMAT_NAMES = {
    "zarr": "Zarr v2 (.zarr)",
    "csv": "Spreadsheet (.csv)",
}
#: A fresh installation's ticked set.
_EXPORT_FORMAT_DEFAULTS = _formats.default_save_formats()

_MBM_TRANSFORM_TYPES = [
    "rigid XY + translational Z",
    "translational XYZ",
    "rigid XYZ",
]

_ATTRIBUTE_ORDER = [
    "vld", "itr", "tid", "loc",
    "efo", "cfr", "dcr", "tim",
    "sta", "fnl", "bot", "eot",
    "gri", "thi", "sqi", "lnc",
    "eco", "ecc", "efc", "fbg",
]

_COMPUTED_ATTRIBUTE_INFO = [
    ("idx", "index of localization data points"),
    ("siz", "the number of localizations within a track"),
    ("dst", "the distance between two adjacent localizations"),
    ("dur", "the time between the first and last points of a track"),
    ("len", "full sum of distance traversed, along the full length of the track"),
    ("spd", "the distance between two points (in meters) divided by time between the two points (in seconds)"),
    ("dt", "time interval from the previous localization in the same track"),
    ("tim_trace", "time stamp zeroed at each track start"),
    ("den", "local density at data point"),
    ("msd_d", "short-lag MSD diffusion coefficient per uninterrupted segment"),
    ("msd_alpha", "descriptive short-lag MSD exponent per segment"),
    ("msd_sigma_apparent", "apparent sigma from the MSD intercept"),
    ("step_angle", "turning angle between consecutive trajectory steps"),
    ("track_straightness", "segment net displacement divided by path length"),
]


def _attribute_tooltip(name: str) -> str:
    """Human-readable hover text for raw MINFLUX attribute preference items."""
    return f"{name}: {describe_path(f'mfx/{name}', is_array=False)}"

_SHORTCUT_LABELS = {
    "focus_main_window": "Focus main window",
    "close_window": "Close current window",
    "show_info": "Show info",
    "dataset_manager": "Dataset Manager",
    "duplicate": "Duplicate",
    "filter": "Filter",
    "next_window": "Next window",
    "previous_window": "Previous window",
    "next_dataset": "Next dataset",
    "previous_dataset": "Previous dataset",
    "open": "Open",
    "save": "Save (MINFLUX Viewer Zarr v2)",
    "render": "Render",
    "tracking_view": "Tracking View",
    "brightness_contrast": "Brightness / Contrast",
    "attribute_plot": "Attribute Plot",
    "attribute_histogram": "Attribute Histogram",
    "scatter_plot": "Loc Scatter Plot",
    "log": "Log",
    "console": "Console",
    "preferences": "Preferences",
}


# Hover help for the Attribute Plot thinning preference. States the mechanism,
# why it exists (measured), and what it costs the reader in accuracy.
class _NoWheelComboBox(QComboBox):
    """Combo box that ignores mouse-wheel scrolling.

    Prevents the wheel from silently changing the selection while the user is
    scrolling a list or page (e.g. the Shortcuts command column).
    """

    def wheelEvent(self, event) -> None:  # noqa: N802 - Qt API
        event.ignore()


class RecentFilesDialog(QDialog):
    """Manage the remembered recent-files history.

    Shows every remembered path (not just the few shown in the menu), supports
    Ctrl/Shift multi-selection, and lets the user remove the selected entries or
    clear all. The edited list is read back via :meth:`result_paths`.
    """

    def __init__(self, paths, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Recent files history")
        self.resize(680, 440)

        root = QVBoxLayout(self)
        self._info = QLabel()
        self._info.setWordWrap(True)
        root.addWidget(self._info)

        self._list = QListWidget()
        self._list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        for p in paths:
            self._list.addItem(str(p))
        root.addWidget(self._list, stretch=1)

        actions = QHBoxLayout()
        remove_btn = QPushButton("Remove selected")
        remove_btn.clicked.connect(self._remove_selected)
        clear_btn = QPushButton("Clear all")
        clear_btn.clicked.connect(self._clear_all)
        actions.addWidget(remove_btn)
        actions.addWidget(clear_btn)
        actions.addStretch(1)
        root.addLayout(actions)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

        self._update_info()

    def _remove_selected(self) -> None:
        for item in self._list.selectedItems():
            self._list.takeItem(self._list.row(item))
        self._update_info()

    def _clear_all(self) -> None:
        self._list.clear()
        self._update_info()

    def _update_info(self) -> None:
        self._info.setText(
            f"<b>{self._list.count()}</b> remembered file(s). Select entries "
            "(Ctrl/Shift for multiple) and <b>Remove selected</b>, or "
            "<b>Clear all</b>. Changes apply when you click OK in Preferences."
        )

    def result_paths(self) -> list[str]:
        return [self._list.item(i).text() for i in range(self._list.count())]


class PreferencesDialog(QDialog):
    """Category-based editor for :data:`AppState.prefs`."""

    def __init__(self, state: AppState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._state = state
        # Work on a deep copy so Cancel really cancels
        self._draft: dict = copy.deepcopy(state.prefs)
        sync_custom_palette(self._draft)
        # What the preferences looked like when this dialog opened. `_accept`
        # diffs the draft against it so only genuinely edited leaves are
        # written back, leaving concurrent writes by the rest of the
        # application intact.
        self._baseline: dict = copy.deepcopy(self._draft)
        self._syncing_colors = False
        self._page_keys: list[list[str]] = []

        self.setWindowTitle("Preferences")
        # Modeless: opened through `show_modeless`, so a preference can be
        # chosen while looking at the view it applies to. `_accept` merges only
        # the edited leaves, which is what makes that safe.
        # Tall enough that the longest page (Shortcuts) fits without resizing.
        self.resize(820, 760)
        self.setMinimumSize(720, 560)

        self._build_ui()
        self._load_draft_into_widgets()
        # The global COLOR dialog edits the same `prefs["colors"]` registry and
        # is also modeless, so both can be open at once. Follow its edits rather
        # than showing a stale swatch and writing it back on OK.
        self._state.colors_changed.connect(self._on_external_colors_changed)

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(10)

        content = QHBoxLayout()
        content.setSpacing(10)

        left = QVBoxLayout()
        left.setSpacing(0)
        self._search_edit = QLineEdit()
        self._search_edit.setPlaceholderText("Search (Ctrl + F)")
        self._search_edit.setClearButtonEnabled(True)
        self._search_edit.textChanged.connect(self._filter_pages)
        left.addWidget(self._search_edit)

        self._page_list = QListWidget()
        self._page_list.setFixedWidth(168)
        self._page_list.setFrameShape(QFrame.Shape.Box)
        self._page_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        # Palette-driven so it stays readable under both light and dark system
        # themes. Hardcoding background:white left non-selected items white-on-white
        # (invisible) under a dark palette — only the selected row was forced black.
        self._page_list.setStyleSheet(
            "QListWidget { border: 1px solid #9aa4b2; }"
            "QListWidget::item { padding: 4px 8px; }"
            "QListWidget::item:selected {"
            " background: palette(highlight); color: palette(highlighted-text); }"
        )
        self._page_list.currentRowChanged.connect(self._stack_page_changed)
        left.addWidget(self._page_list, stretch=1)
        content.addLayout(left)

        self._stack_frame = QFrame()
        self._stack_frame.setObjectName("prefStackFrame")
        self._stack_frame.setFrameShape(QFrame.Shape.Box)
        # Scope the border to the frame itself via its object name. A bare
        # `QFrame { ... }` rule cascades to every descendant QLabel (QLabel is a
        # QFrame), which is what painted the form labels as white boxes with
        # invisible text under a dark palette. Background is left palette-driven.
        self._stack_frame.setStyleSheet(
            "#prefStackFrame { border: 1px solid #9aa4b2; }"
            "QGroupBox { margin-top: 10px; padding: 10px 8px 8px 8px; }"
            "QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 3px; }"
        )
        stack_layout = QVBoxLayout(self._stack_frame)
        stack_layout.setContentsMargins(12, 12, 12, 12)
        self._stack = QStackedWidget()
        stack_layout.addWidget(self._stack)
        content.addWidget(self._stack_frame, stretch=1)

        self._add_page("File", self._build_file_tab(), ["file"])
        self._add_page("Data", self._build_data_tab(), ["data"])
        self._add_page("Attributes", self._build_attributes_tab(), ["attributes"])
        from minflux_viewer.ui.settings.prefs_process import build_process_page
        self._process_page = build_process_page()
        self._add_page("Process", self._process_page, ["process"])
        self._add_page("Tracking", self._build_tracking_tab(), ["tracking"])
        self._add_page("Appearance", self._build_plot_tab(), ["plot", "colors"])
        self._add_page("MBM Handling", self._build_mbm_tab(), ["mbm_handling"])
        self._add_page("Shortcuts", self._build_shortcuts_tab(), ["shortcuts"])
        self._add_page("Plugin", self._build_plugin_tab(), ["plugin", "file"])
        self._page_list.setCurrentRow(0)

        QShortcut(QKeySequence("Ctrl+F"), self, activated=self._search_edit.setFocus)
        root.addLayout(content, stretch=1)

        # ── Buttons ─────────────────────────────────────────────────
        btns = QHBoxLayout()
        reset_btn = QPushButton("Reset")
        reset_btn.setToolTip("Restore defaults for the currently visible tab.")
        reset_btn.clicked.connect(self._reset_current_tab)
        btns.addWidget(reset_btn)

        btns.addStretch()

        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btns.addWidget(cancel_btn)

        ok_btn = QPushButton("OK")
        ok_btn.setDefault(True)
        ok_btn.clicked.connect(self._accept)
        btns.addWidget(ok_btn)
        root.addLayout(btns)

    def _add_page(self, name: str, widget: QWidget, keys: list[str]) -> None:
        item = QListWidgetItem(name)
        item.setData(Qt.ItemDataRole.UserRole, self._stack.count())
        item.setData(Qt.ItemDataRole.UserRole + 1, name.lower())
        self._page_list.addItem(item)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(widget)
        self._stack.addWidget(scroll)
        self._page_keys.append(keys)

    def _stack_page_changed(self, row: int) -> None:
        item = self._page_list.item(row)
        if item is None or item.isHidden():
            return
        idx = int(item.data(Qt.ItemDataRole.UserRole))
        self._stack.setCurrentIndex(idx)

    def _filter_pages(self, text: str) -> None:
        query = text.strip().lower()
        first_visible = -1
        for row in range(self._page_list.count()):
            item = self._page_list.item(row)
            visible = query in str(item.data(Qt.ItemDataRole.UserRole + 1))
            item.setHidden(not visible)
            if visible and first_visible < 0:
                first_visible = row
        current = self._page_list.currentItem()
        if current is None or current.isHidden():
            self._page_list.setCurrentRow(first_visible)

    # -- File tab ----------------------------------------------------

    def _build_file_tab(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        form.setContentsMargins(20, 30, 20, 20)
        form.setHorizontalSpacing(14)
        form.setVerticalSpacing(10)

        self._files_in_history = QSpinBox()
        self._files_in_history.setRange(0, 100)
        self._files_in_history.setMinimumWidth(70)
        form.addRow("Files in history", self._files_in_history)

        self._clear_history_btn = QPushButton("Clear file history…")
        self._clear_history_btn.setToolTip(
            "Review the full remembered recent-files list; remove selected "
            "entries (Ctrl/Shift multi-select) or clear all."
        )
        self._clear_history_btn.clicked.connect(self._open_recent_files_manager)
        form.addRow("Recent files", self._clear_history_btn)

        self._msr_open_mode = QComboBox()
        self._msr_open_mode.addItem("Open in MSR Reader", "reader")
        self._msr_open_mode.addItem("Directly open in MINFLUX viewer", "direct")
        self._msr_open_mode.setToolTip(
            "Vendor MSRs open through this route. Saved viewer MSRs always restore their saved state.")
        form.addRow("MSR file opening", self._msr_open_mode)

        self._keep_last_folder = QCheckBox("current data folder as the default folder")
        form.addRow("", self._keep_last_folder)

        self._confirm_overwrite = QCheckBox("confirm before overwriting an existing file")
        form.addRow("", self._confirm_overwrite)

        self._close_paraview = QCheckBox("close ParaView when exiting the application")
        form.addRow("", self._close_paraview)

        self._check_updates = QCheckBox("check for updates on startup")
        self._check_updates.setToolTip(
            "On startup, check the GitHub releases page for a newer version. "
            "Only notifies when an update is available; no data is sent."
        )
        form.addRow("", self._check_updates)

        self._temp_folder_edit, temp_row = self._browse_row(
            self._browse_temp_folder, file_mode=False,
        )
        self._temp_folder_edit.setPlaceholderText("(empty = system temp folder)")
        self._temp_folder_edit.setToolTip(
            "App-wide folder for any temporary files the application may write "
            "(empty = system temp). This is the single place to set a temp folder."
        )
        form.addRow("Temporary folder", temp_row)

        return w

    # -- Data tab ----------------------------------------------------

    def _build_data_tab(self) -> QWidget:
        w = QWidget()
        root = QVBoxLayout(w)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(6)

        cache_row = QHBoxLayout()
        cache_row.addWidget(QLabel("Coordinate cache:"))
        self._coordinate_cache_percent = QSpinBox()
        self._coordinate_cache_percent.setRange(0, 100)
        self._coordinate_cache_percent.setSuffix(" % of physical RAM")
        self._coordinate_cache_percent.setToolTip(
            "Maximum memory retained by shared coordinate views. 0 disables caching.\n"
            "This is not a total application memory limit: open views and in-progress\n"
            "calculations may retain additional arrays. Changes apply immediately on OK.")
        cache_row.addWidget(self._coordinate_cache_percent)
        cache_row.addStretch()
        root.addLayout(cache_row)

        operation_row = QHBoxLayout()
        operation_row.addWidget(QLabel("Background operation estimates:"))
        self._operation_memory_percent = QSpinBox()
        self._operation_memory_percent.setRange(1, 100)
        self._operation_memory_percent.setSuffix(" % of physical RAM")
        self._operation_memory_percent.setToolTip(
            "Shared admission budget for estimated transient memory of supported jobs.\n"
            "Separate from coordinate-cache retention, imported data and open views.\n"
            "Not a total RSS limit. Work exceeding admission is refused without waiting.")
        operation_row.addWidget(self._operation_memory_percent)
        operation_row.addWidget(QLabel("Queued/running job limit:"))
        self._background_job_limit = QSpinBox()
        self._background_job_limit.setRange(1, 256)
        operation_row.addWidget(self._background_job_limit)
        operation_row.addStretch()
        root.addLayout(operation_row)

        # "When opening data file:" section
        root.addWidget(self._section_label("When opening data file:"))

        self._only_valid = QCheckBox("only valid localizations (vld check)")
        self._only_valid.setToolTip(
            "Keep only localizations flagged valid (vld).\n\n"
            "Unchecking also shows the invalid ones, which is only visible for m2205 "
            "data — there invalid localizations carry real coordinates. In m2410 "
            "data they carry NaN coordinates, so they cannot be drawn and this "
            "setting has no effect.")
        root.addLayout(self._indent(self._only_valid))

        # NEW 2D/3D threshold row
        z_row = QHBoxLayout()
        z_row.addSpacing(18)
        self._enforce_z = QCheckBox("min Z range to be recognized as 3D data")
        z_row.addWidget(self._enforce_z)
        self._min_z_spin = QDoubleSpinBox()
        self._min_z_spin.setRange(0.0, 10000.0)
        self._min_z_spin.setDecimals(2)
        self._min_z_spin.setMinimumWidth(88)
        z_row.addWidget(self._min_z_spin)
        z_row.addWidget(QLabel("nm"))
        z_row.addStretch()
        root.addLayout(z_row)
        z_tip = (
            "Decides whether a dataset is 2D or 3D.\n\n"
            "Even in a 2D acquisition Z is rarely exactly zero — it fluctuates in the "
            "picometre range, which would otherwise read as 3D. Below this range Z is "
            "flattened to zero and the dataset is treated as 2D.")
        self._enforce_z.setToolTip(z_tip)
        self._min_z_spin.setToolTip(z_tip)
        # Enable the spin box only when the checkbox is on
        self._enforce_z.toggled.connect(self._min_z_spin.setEnabled)

        root.addSpacing(6)

        # Compute section
        root.addWidget(self._section_label("Compute:"))

        z_scaling_factor_row = QHBoxLayout()
        z_scaling_factor_row.addSpacing(18)
        self._estimate_z_scaling_factor = QCheckBox(
            "estimate Z scaling factor from trace anisotropy"
        )
        self._estimate_z_scaling_factor.setToolTip(
            "Estimate the dimensionless multiplier in z_calibrated = z_raw × factor "
            "from raw last-valid trace dimensions. This empirical method does not "
            "calculate the factor from refractive indices."
        )
        z_scaling_factor_row.addWidget(self._estimate_z_scaling_factor)
        self._use_fixed_z_scaling_factor = QCheckBox("use fixed Z scaling factor")
        z_scaling_factor_row.addWidget(self._use_fixed_z_scaling_factor)
        self._z_scaling_factor_spin = QDoubleSpinBox()
        self._z_scaling_factor_spin.setRange(0.0, 10.0)
        self._z_scaling_factor_spin.setDecimals(4)
        self._z_scaling_factor_spin.setSingleStep(0.01)
        self._z_scaling_factor_spin.setMaximumWidth(90)
        z_scaling_factor_row.addWidget(self._z_scaling_factor_spin)
        z_scaling_factor_row.addStretch()
        root.addLayout(z_scaling_factor_row)

        self._estimate_z_scaling_factor.toggled.connect(self._on_estimate_z_scaling_factor_toggled)
        self._use_fixed_z_scaling_factor.toggled.connect(self._on_use_fixed_z_scaling_factor_toggled)

        loc_prec_row = QHBoxLayout()
        loc_prec_row.addSpacing(18)
        self._compute_loc_prec = QCheckBox("Localization Precision")
        loc_prec_row.addWidget(self._compute_loc_prec)
        self._loc_prec_method = QComboBox()
        self._loc_prec_method.addItem("StdDev per Trace", "stddev")
        self._loc_prec_method.addItem("CRLB", "crlb")
        self._loc_prec_method.addItem("FRC", "frc")
        self._loc_prec_method.setMinimumWidth(150)
        self._compute_loc_prec.toggled.connect(self._loc_prec_method.setEnabled)
        loc_prec_row.addWidget(self._loc_prec_method)
        loc_prec_row.addStretch()
        root.addLayout(loc_prec_row)

        density_row = QHBoxLayout()
        density_row.addSpacing(18)
        self._compute_density = QCheckBox("local density within radius")
        density_row.addWidget(self._compute_density)
        self._density_radius = QDoubleSpinBox()
        self._density_radius.setRange(0.0, 100000.0)
        self._density_radius.setDecimals(0)
        self._density_radius.setMinimumWidth(90)
        density_row.addWidget(self._density_radius)
        density_row.addWidget(QLabel("nm"))
        density_row.addStretch()
        root.addLayout(density_row)

        root.addSpacing(6)

        # Show section
        root.addWidget(self._section_label("Show:"))
        show_row1 = QHBoxLayout()
        show_row1.addSpacing(18)
        self._show_data_info = QCheckBox("data info...")
        self._show_dataset_manager = QCheckBox("Dataset Manager")
        show_row1.addWidget(self._show_data_info)
        show_row1.addSpacing(40)
        show_row1.addWidget(self._show_dataset_manager)
        show_row1.addStretch()
        root.addLayout(show_row1)

        show_row2 = QHBoxLayout()
        show_row2.addSpacing(18)
        self._show_attr = QCheckBox("attribute plot")
        self._show_scatter = QCheckBox("scatter plot")
        show_row2.addWidget(self._show_attr)
        show_row2.addSpacing(40)
        show_row2.addWidget(self._show_scatter)
        show_row2.addStretch()
        root.addLayout(show_row2)

        show_row3 = QHBoxLayout()
        show_row3.addSpacing(18)
        self._show_hist = QCheckBox("histogram plot")
        self._show_render = QCheckBox("render view")
        show_row3.addWidget(self._show_hist)
        show_row3.addSpacing(40)
        show_row3.addWidget(self._show_render)
        show_row3.addStretch()
        root.addLayout(show_row3)

        # "When saving/exporting data file:" section — defaults that shrink the
        # per-save dialog.
        root.addSpacing(6)
        root.addWidget(self._section_label("When saving / exporting data file:"))

        # Each format with what it is for -- as hover help, not printed under
        # every row: the page is a list of choices, and six paragraphs of prose
        # buried the checkboxes they belong to. Names and blurbs both come from
        # the format registry, so they cannot drift from the menus.
        label_row = QHBoxLayout()
        label_row.addSpacing(18)
        formats_label = QLabel("Enabled formats:")
        # .msr has no checkbox; why is hover help like every format's own text.
        formats_label.setToolTip(
            "Formats offered by File > Save As and Save / export data.\n\n"
            + _formats.spec_for("msr").blurb)
        self._export_formats_label = formats_label
        label_row.addWidget(formats_label)
        label_row.addStretch()
        root.addLayout(label_row)
        self._export_format_checks: dict[str, QCheckBox] = {}
        for group in _EXPORT_FORMAT_ROWS:
            row = QHBoxLayout()
            row.addSpacing(36)
            for key in group:
                spec = _formats.spec_for(key)
                cb = QCheckBox(_PREF_FORMAT_NAMES.get(key, spec.label))
                cb.setToolTip(spec.blurb or spec.label)
                self._export_format_checks[key] = cb
                row.addWidget(cb)
                row.addSpacing(18)
            row.addStretch()
            root.addLayout(row)

        content_row = QHBoxLayout()
        content_row.addSpacing(18)
        content_row.addWidget(QLabel("Data content:"))
        self._export_content_raw = QCheckBox("raw canonical (all iterations)")
        self._export_content_snapshot = QCheckBox("processed snapshot (current view)")
        self._export_content_raw.setToolTip(
            "The untouched all-iteration data; reloads and re-applies the recipe.")
        self._export_content_snapshot.setToolTip(
            "The current view with Z scaling factor/transform/filter baked in; self-contained.")
        content_row.addWidget(self._export_content_raw)
        content_row.addSpacing(20)
        content_row.addWidget(self._export_content_snapshot)
        content_row.addStretch()
        root.addLayout(content_row)

        # Wording and tooltips come from the Save / export dialog, which shows
        # the same three options -- they must read identically in both places.
        # They are full sentences, so this is a stacked block, not a row.
        inc_row = QHBoxLayout()
        inc_row.addSpacing(18)
        inc_row.addWidget(QLabel("Include:"))
        inc_row.addStretch()
        root.addLayout(inc_row)
        self._export_inc_attrs = QCheckBox(_save_dialog.LBL_ATTRS)
        self._export_inc_attrs.setToolTip(_save_dialog.TIP_ATTRS)
        self._export_inc_derived = QCheckBox(_save_dialog.LBL_DERIVED)
        self._export_inc_derived.setToolTip(_save_dialog.TIP_DERIVED)
        self._export_inc_recipe = QCheckBox(_save_dialog.LBL_RECIPE)
        self._export_inc_recipe.setToolTip(_save_dialog.TIP_RECIPE)
        for check in (self._export_inc_attrs, self._export_inc_derived,
                      self._export_inc_recipe):
            check_row = QHBoxLayout()
            check_row.addSpacing(36)
            check_row.addWidget(check)
            check_row.addStretch()
            root.addLayout(check_row)

        filt_row = QHBoxLayout()
        filt_row.addSpacing(18)
        filt_row.addWidget(QLabel(_save_dialog.LBL_FILTER))
        self._export_filter_mode = QComboBox()
        self._export_filter_mode.addItem(_save_dialog.LBL_FILTER_FLAG, "flag")
        self._export_filter_mode.addItem(_save_dialog.LBL_FILTER_APPLY, "apply")
        self._export_filter_mode.setToolTip(_save_dialog.TIP_FILTER)
        filt_row.addWidget(self._export_filter_mode)
        filt_row.addStretch()
        root.addLayout(filt_row)

        root.addStretch()
        return w

    # -- Tracking tab ------------------------------------------------

    def _build_tracking_tab(self) -> QWidget:
        w = QWidget()
        root = QVBoxLayout(w)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(10)

        group = QGroupBox("Timestamp preprocessing")
        form = QFormLayout(group)
        form.setHorizontalSpacing(14)
        form.setVerticalSpacing(10)

        precision_row = QHBoxLayout()
        self._tracking_precision_value = QDoubleSpinBox()
        self._tracking_precision_value.setRange(0.000001, 1.0e9)
        self._tracking_precision_value.setDecimals(6)
        self._tracking_precision_value.setSingleStep(0.1)
        self._tracking_precision_value.setMinimumWidth(110)
        self._tracking_precision_unit = QComboBox()
        for label, value in (("s", "s"), ("ms", "ms"), ("µs", "us"), ("ns", "ns")):
            self._tracking_precision_unit.addItem(label, value)
        precision_tip = (
            "Round the canonical 'tim' values to this precision before each "
            "trace onset is set to zero. The default 1 µs is a rounding "
            "resolution, not an assumed acquisition interval: the view always "
            "measures the actual interval from the loaded data."
        )
        self._tracking_precision_value.setToolTip(precision_tip)
        self._tracking_precision_unit.setToolTip(precision_tip)
        precision_row.addWidget(self._tracking_precision_value)
        precision_row.addWidget(self._tracking_precision_unit)
        precision_row.addStretch()
        form.addRow("Round timestamp precision to", precision_row)
        root.addWidget(group)

        analysis_group = QGroupBox("Computed on tracking analysis")
        analysis_layout = QVBoxLayout(analysis_group)
        self._tracking_materialize_attributes = QCheckBox(
            "Add selected attributes to the dataset after a successful analysis")
        self._tracking_materialize_attributes.setToolTip(
            "The MSD workbench expands accepted per-segment results onto source "
            "localizations. Excluded/filtered rows remain NaN, and method "
            "parameters and citations are retained as provenance.")
        analysis_layout.addWidget(self._tracking_materialize_attributes)
        self._tracking_attribute_checks: dict[str, QCheckBox] = {}
        attribute_grid = QGridLayout()
        attribute_info = (
            ("msd_d", "short-lag diffusion coefficient"),
            ("msd_alpha", "descriptive anomalous exponent"),
            ("msd_sigma_apparent", "apparent sigma from MSD intercept"),
            ("step_angle", "turning angle between steps"),
            ("track_straightness", "uninterrupted-segment straightness"),
        )
        for position, (name, description) in enumerate(attribute_info):
            check = QCheckBox(f"{name}: {description}")
            check.setToolTip(
                "A fit is stored only when its diagnostic reason is 'ok'. "
                "This attribute is user-visible and can be filtered or plotted.")
            self._tracking_attribute_checks[name] = check
            attribute_grid.addWidget(check, position // 2, position % 2)
        analysis_layout.addLayout(attribute_grid)
        root.addWidget(analysis_group)

        view_group = QGroupBox("Tracking View defaults")
        view_form = QFormLayout(view_group)
        view_form.setHorizontalSpacing(14)
        view_form.setVerticalSpacing(7)

        mode_row = QHBoxLayout()
        self._tracking_default_axis = QComboBox()
        self._tracking_default_axis.addItem("Each trace from zero", "trace")
        self._tracking_default_axis.addItem("Absolute timestamp", "absolute")
        self._tracking_default_axis.addItem("Relative index", "index")
        self._tracking_default_projection = QComboBox()
        for projection in ("XY", "XZ", "YZ", "3D"):
            self._tracking_default_projection.addItem(projection, projection)
        mode_row.addWidget(self._tracking_default_axis)
        mode_row.addWidget(QLabel("Projection"))
        mode_row.addWidget(self._tracking_default_projection)
        mode_row.addStretch()
        view_form.addRow("Initial axis", mode_row)

        tail_row = QHBoxLayout()
        self._tracking_tail_fraction = QDoubleSpinBox()
        self._tracking_tail_fraction.setRange(0.01, 100.0)
        self._tracking_tail_fraction.setDecimals(2)
        self._tracking_tail_fraction.setSuffix(" % of axis")
        self._tracking_tail_color_mode = QComboBox()
        for mode in ("Channel", "Time"):
            self._tracking_tail_color_mode.addItem(mode, mode)
        self._tracking_tail_bands = QSpinBox()
        self._tracking_tail_bands.setRange(1, 24)
        self._tracking_tail_width = QDoubleSpinBox()
        self._tracking_tail_width.setRange(0.1, 20.0)
        self._tracking_tail_width.setDecimals(1)
        tail_row.addWidget(self._tracking_tail_fraction)
        tail_row.addWidget(QLabel("colour"))
        tail_row.addWidget(self._tracking_tail_color_mode)
        tail_row.addWidget(QLabel("bands"))
        tail_row.addWidget(self._tracking_tail_bands)
        tail_row.addWidget(QLabel("width"))
        tail_row.addWidget(self._tracking_tail_width)
        tail_row.addStretch()
        view_form.addRow("Tail", tail_row)

        opacity_row = QHBoxLayout()
        self._tracking_tail_head_opacity = QSpinBox()
        self._tracking_tail_head_opacity.setRange(0, 255)
        self._tracking_tail_tip_opacity = QSpinBox()
        self._tracking_tail_tip_opacity.setRange(0, 255)
        opacity_row.addWidget(QLabel("head"))
        opacity_row.addWidget(self._tracking_tail_head_opacity)
        opacity_row.addWidget(QLabel("tip"))
        opacity_row.addWidget(self._tracking_tail_tip_opacity)
        self._tracking_tail_grow = QCheckBox("grow from start")
        opacity_row.addWidget(self._tracking_tail_grow)
        opacity_row.addStretch()
        view_form.addRow("Tail opacity", opacity_row)

        head_row = QHBoxLayout()
        self._tracking_head_symbol = QComboBox()
        for label, symbol in (
            ("Star", "star"), ("Circle", "o"), ("Triangle", "t"),
            ("Diamond", "d"), ("Plus", "+"),
        ):
            self._tracking_head_symbol.addItem(label, symbol)
        self._tracking_head_size = QSpinBox()
        self._tracking_head_size.setRange(2, 64)
        head_row.addWidget(self._tracking_head_symbol)
        head_row.addWidget(QLabel("size"))
        head_row.addWidget(self._tracking_head_size)
        head_row.addStretch()
        view_form.addRow("Head marker", head_row)

        backdrop_row = QHBoxLayout()
        self._tracking_backdrop_mode = QComboBox()
        for value in ("Render", "Scatter", "None"):
            self._tracking_backdrop_mode.addItem(value, value)
        self._tracking_backdrop_level = QComboBox()
        for value in ("Faint", "Normal", "Strong"):
            self._tracking_backdrop_level.addItem(value, value)
        backdrop_row.addWidget(self._tracking_backdrop_mode)
        backdrop_row.addWidget(QLabel("brightness"))
        backdrop_row.addWidget(self._tracking_backdrop_level)
        backdrop_row.addStretch()
        view_form.addRow("Structure backdrop", backdrop_row)

        playback_row = QHBoxLayout()
        self._tracking_playback_rate = QDoubleSpinBox()
        self._tracking_playback_rate.setRange(0.1, 120.0)
        self._tracking_playback_rate.setDecimals(1)
        self._tracking_playback_rate.setSuffix(" steps/s")
        self._tracking_playback_loop = QCheckBox("loop")
        playback_row.addWidget(self._tracking_playback_rate)
        playback_row.addWidget(self._tracking_playback_loop)
        playback_row.addStretch()
        view_form.addRow("Playback", playback_row)

        role_row = QHBoxLayout()
        self._tracking_role_displacement = QDoubleSpinBox()
        self._tracking_role_displacement.setRange(0.0, 1.0e6)
        self._tracking_role_displacement.setDecimals(1)
        self._tracking_role_displacement.setSuffix(" nm")
        self._tracking_role_min_locs = QSpinBox()
        self._tracking_role_min_locs.setRange(2, 1_000_000)
        role_row.addWidget(self._tracking_role_displacement)
        role_row.addWidget(QLabel("minimum median localizations"))
        role_row.addWidget(self._tracking_role_min_locs)
        role_row.addStretch()
        view_form.addRow("Automatic Tracking role", role_row)
        root.addWidget(view_group)

        note = QLabel(
            "The Tracking View and analysis workbench round only their derived "
            "working time axis; canonical 'tim' is never changed. Trace onset is "
            "zeroed before filtering. Missing or removed rows become explicit "
            "segment boundaries and positions are never interpolated by default."
        )
        note.setWordWrap(True)
        note.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        root.addWidget(note)
        root.addStretch()
        return w

    # -- Plot tab ----------------------------------------------------

    def _color_button(self, initial, title: str) -> ColorSwatchButton:
        button = ColorSwatchButton(initial)

        def edit() -> None:
            chosen = choose_rgba(self, button.rgba(), title)
            if chosen is not None:
                button.set_rgba(chosen)

        button.clicked.connect(edit)
        return button

    def _build_plot_tab(self) -> QWidget:
        w = QWidget()
        root = QVBoxLayout(w)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(8)

        # ── Render View ──────────────────────────────────────────────
        grp_render = QGroupBox("Render View")
        form_render = QFormLayout(grp_render)
        form_render.setHorizontalSpacing(12)
        form_render.setVerticalSpacing(6)

        pixel_row = QHBoxLayout()
        self._px_spin = QDoubleSpinBox()
        self._px_spin.setRange(0.1, 10000.0)
        self._px_spin.setDecimals(2)
        self._px_spin.setSingleStep(0.5)
        self._px_spin.setMaximumWidth(120)
        pixel_row.addWidget(self._px_spin)
        pixel_row.addWidget(QLabel("nm"))
        pixel_row.addStretch()
        form_render.addRow("Pixel size", pixel_row)

        self._render_cmap_combo = QComboBox()
        self._render_cmap_combo.addItems(_RENDER_CMAPS)
        form_render.addRow("Colormap", self._render_cmap_combo)

        self._render_xy_origin_combo = QComboBox()
        for label, value in _XY_ORIGIN_OPTIONS:
            self._render_xy_origin_combo.addItem(label, value)
        form_render.addRow("Display XY coordinates as", self._render_xy_origin_combo)

        render_method_row = QHBoxLayout()
        self._render_method_combo = QComboBox()
        for method in RENDER_METHOD_PREFERENCE_ORDER:
            self._render_method_combo.addItem(RENDER_METHOD_LABELS[method], method)
        self._render_method_help = QPushButton("Help")
        self._render_method_help.setToolTip(
            "Explain the scientific assumptions and visual effect of each render method."
        )
        self._render_method_help.clicked.connect(self._show_render_method_help)
        render_method_row.addWidget(self._render_method_combo, 1)
        render_method_row.addWidget(self._render_method_help)
        form_render.addRow("Default render method", render_method_row)

        root.addWidget(grp_render)

        # ── Scatter Plot ─────────────────────────────────────────────
        grp_scatter = QGroupBox("Scatter Plot")
        form_scatter = QFormLayout(grp_scatter)
        form_scatter.setHorizontalSpacing(12)
        form_scatter.setVerticalSpacing(6)

        self._scatter_color_by_combo = QComboBox()
        self._scatter_color_by_combo.addItems(_SCATTER_COLOR_BY_OPTIONS)
        form_scatter.addRow("Color by", self._scatter_color_by_combo)

        self._scatter_cmap_combo = QComboBox()
        self._scatter_cmap_combo.addItems(_SCATTER_CMAPS)
        form_scatter.addRow("Colormap", self._scatter_cmap_combo)

        self._scatter_xy_origin_combo = QComboBox()
        for label, value in _XY_ORIGIN_OPTIONS:
            self._scatter_xy_origin_combo.addItem(label, value)
        form_scatter.addRow("Display XY coordinates as", self._scatter_xy_origin_combo)

        root.addWidget(grp_scatter)

        # ── Attribute Plot ───────────────────────────────────────────
        grp_attr = QGroupBox("Attribute Plot")
        form_attr = QFormLayout(grp_attr)
        form_attr.setHorizontalSpacing(12)
        form_attr.setVerticalSpacing(6)

        attr_colors = QHBoxLayout()
        attr_colors.addWidget(QLabel("data"))
        self._attribute_data_color = self._color_button(
            DEFAULT_COLOR_PREFS["viewer"]["attribute_data"],
            "Attribute Plot data color",
        )
        attr_colors.addWidget(self._attribute_data_color)
        attr_colors.addWidget(QLabel("background"))
        self._attribute_background_color = self._color_button(
            DEFAULT_COLOR_PREFS["viewer"]["attribute_background"],
            "Attribute Plot background color",
        )
        attr_colors.addWidget(self._attribute_background_color)
        attr_colors.addStretch(1)
        form_attr.addRow("Colors", attr_colors)

        root.addWidget(grp_attr)

        # ── Histogram Plot ───────────────────────────────────────────
        grp_hist = QGroupBox("Histogram Plot")
        hist_layout = QVBoxLayout(grp_hist)
        hist_layout.setSpacing(4)

        hist_colors = QHBoxLayout()
        hist_colors.addWidget(QLabel("data"))
        self._histogram_data_color = self._color_button(
            DEFAULT_COLOR_PREFS["viewer"]["histogram_data"],
            "Histogram data color",
        )
        hist_colors.addWidget(self._histogram_data_color)
        hist_colors.addWidget(QLabel("background"))
        self._histogram_background_color = self._color_button(
            DEFAULT_COLOR_PREFS["viewer"]["histogram_background"],
            "Histogram background color",
        )
        hist_colors.addWidget(self._histogram_background_color)
        hist_colors.addStretch(1)
        hist_layout.addLayout(hist_colors)

        # Row 1 — trace read-outs offered in the histogram's "As" dropdown.
        hist_values = QHBoxLayout()
        hist_values.addWidget(QLabel("show trace value(s):"))
        self._hist_trace_checks: dict[str, QCheckBox] = {}
        for mode, label in _HIST_TRACE_VALUES:
            cb = QCheckBox(label)
            cb.setToolTip(aggregation_description(mode) or "")
            self._hist_trace_checks[mode] = cb
            hist_values.addWidget(cb)
        hist_values.addStretch()
        hist_layout.addLayout(hist_values)

        # Row 2 — pooled modes offered in the histogram's "Iter" dropdown.
        hist_iters = QHBoxLayout()
        hist_iters.addWidget(QLabel("show all iteration value(s):"))
        self._hist_iter_checks: dict[str, QCheckBox] = {}
        for key in POOL_KEYS:
            cb = QCheckBox(key)
            cb.setToolTip(_HIST_ITER_TOOLTIPS[key])
            self._hist_iter_checks[key] = cb
            hist_iters.addWidget(cb)
        hist_iters.addStretch()
        hist_layout.addLayout(hist_iters)

        root.addWidget(grp_hist)

        # ── Filter ───────────────────────────────────────────────────
        grp_filter = QGroupBox("Filter")
        form_filter = QFormLayout(grp_filter)
        form_filter.setHorizontalSpacing(12)
        form_filter.setVerticalSpacing(6)

        self._filter_range_color = self._color_button(
            DEFAULT_COLOR_PREFS["viewer"]["filter_range"], "Filter range color"
        )
        form_filter.addRow("Range color", self._filter_range_color)

        bounds_row = QHBoxLayout()
        self._filter_bounds_color = self._color_button(
            DEFAULT_COLOR_PREFS["viewer"]["filter_bounds"], "Filter bounds color"
        )
        bounds_row.addWidget(self._filter_bounds_color)
        bounds_row.addWidget(QLabel("size"))
        self._filter_bounds_size = QSpinBox()
        self._filter_bounds_size.setRange(1, 10)
        self._filter_bounds_size.setMinimumWidth(62)
        bounds_row.addWidget(self._filter_bounds_size)
        bounds_row.addWidget(QLabel("px"))
        bounds_row.addStretch()
        form_filter.addRow("Bounds color", bounds_row)

        self._filter_text_color = self._color_button(
            DEFAULT_COLOR_PREFS["viewer"]["filter_text"], "Filter text color"
        )
        form_filter.addRow("Text color", self._filter_text_color)

        root.addWidget(grp_filter)

        # ── ROI ──────────────────────────────────────────────────────
        grp_roi = QGroupBox("ROI")
        form_roi = QFormLayout(grp_roi)
        form_roi.setHorizontalSpacing(12)
        form_roi.setVerticalSpacing(6)

        self._roi_color = self._color_button(
            DEFAULT_COLOR_PREFS["viewer"]["roi_edge"], "ROI edge color"
        )
        form_roi.addRow("Color", self._roi_color)

        edge_row = QHBoxLayout()
        self._roi_edge_size = QSpinBox()
        self._roi_edge_size.setRange(1, 10)
        self._roi_edge_size.setMinimumWidth(62)
        edge_row.addWidget(self._roi_edge_size)
        edge_row.addWidget(QLabel("px"))
        edge_row.addStretch()
        form_roi.addRow("Edge size", edge_row)

        widget_row = QHBoxLayout()
        self._roi_edit_widget_size = QSpinBox()
        self._roi_edit_widget_size.setRange(4, 32)
        self._roi_edit_widget_size.setMinimumWidth(62)
        corner_tip = (
            "Size of the ROI's corner handles — the mouse-interaction edit "
            "widgets you drag to move, resize or rotate a ROI."
        )
        self._roi_edit_widget_size.setToolTip(corner_tip)
        widget_row.addWidget(self._roi_edit_widget_size)
        widget_row.addWidget(QLabel("px"))
        widget_row.addStretch()
        corner_label = QLabel("Corner size")
        corner_label.setToolTip(corner_tip)
        form_roi.addRow(corner_label, widget_row)

        # The highlight color is set in the COLOR dialog now, so the label no
        # longer claims it follows the ROI color.
        self._roi_highlight_in_roi = QCheckBox(
            "highlight data inside ROI region")
        self._roi_highlight_in_roi.setToolTip(
            "Highlight the in-ROI localizations on the view where the ROI is "
            "drawn. Uncheck to draw the ROI without recoloring the data under it.")
        form_roi.addRow("", self._roi_highlight_in_roi)

        self._roi_sync_highlight = QCheckBox(
            "sync data ROI highlight on all views of the same dataset")
        self._roi_sync_highlight.setToolTip(
            "Also highlight the in-ROI data in the dataset's other open views "
            "(scatter, histogram, attribute plot, …). Independent of the option "
            "above: you can suppress the highlight on the drawing view yet still "
            "see it synced on the others.")
        form_roi.addRow("", self._roi_sync_highlight)

        root.addWidget(grp_roi)

        # ── Overlay ──────────────────────────────────────────────────
        grp_overlay = QGroupBox("Overlay")
        overlay_layout = QVBoxLayout(grp_overlay)
        overlay_layout.setSpacing(4)
        overlay_layout.addWidget(QLabel("dataset LUT/color setting"))

        overlay_row = QHBoxLayout()
        self._overlay_color_buttons: list[ColorSwatchButton] = []
        for i in range(6):
            overlay_row.addWidget(QLabel(_OVERLAY_ORDINALS[i]))
            button = self._color_button(
                DEFAULT_COLOR_PREFS["viewer"]["overlay"][i],
                f"Overlay {_OVERLAY_ORDINALS[i]} channel color",
            )
            self._overlay_color_buttons.append(button)
            overlay_row.addWidget(button)
            if i < 5:
                overlay_row.addSpacing(14)
        overlay_row.addStretch()
        overlay_layout.addLayout(overlay_row)

        root.addWidget(grp_overlay)

        root.addStretch()
        return w

    def _show_render_method_help(self) -> None:
        sections = [
            f"{RENDER_METHOD_LABELS[method]}\n{RENDER_METHOD_TIPS[method]}"
            for method in RENDER_METHOD_PREFERENCE_ORDER
        ]
        QMessageBox.information(
            self,
            "Render Methods",
            "The render method reconstructs the localization point cloud "
            "as a scalar image. The methods make different assumptions about "
            "pixel occupancy, localization uncertainty, and sampling density.\n\n"
            + "\n\n".join(sections),
        )

    # -- Plugin tab --------------------------------------------------

    def _build_plugin_tab(self) -> QWidget:
        w = QWidget()
        root = QVBoxLayout(w)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(8)

        root.addWidget(self._section_label("ParaView:"))
        self._paraview_edit, pv_row = self._browse_row(
            self._browse_paraview_exe, file_mode=True,
        )
        root.addLayout(self._form_row("Executable path", pv_row))

        root.addSpacing(8)
        root.addWidget(self._section_label("MSR Reader plugin:"))

        self._msr_remember = QCheckBox(
            "remember last used folders (export and file-open)"
        )
        msr_row = QHBoxLayout()
        msr_row.addSpacing(12)
        msr_row.addWidget(self._msr_remember)
        msr_row.addStretch()
        root.addLayout(msr_row)

        self._msr_omit_names = QCheckBox("omit long file name")
        self._msr_omit_position = QComboBox()
        for position in ("start", "end", "middle"):
            self._msr_omit_position.addItem(position, position)
        self._msr_omit_names.toggled.connect(self._msr_omit_position.setEnabled)
        names_row = QHBoxLayout()
        names_row.addSpacing(12)
        names_row.addWidget(self._msr_omit_names)
        names_row.addWidget(QLabel("on"))
        names_row.addWidget(self._msr_omit_position)
        names_row.addStretch()
        root.addLayout(names_row)

        # Extension-layer groups. Each lives in its own module so that the
        # plugin-discovery and external-library work can add a Preferences
        # group without both editing this file. The seam is exactly the three
        # calls here + in _load_values / _save_values; do not add a fourth.
        from minflux_viewer.ui.settings.prefs_plugin_paths import build_plugin_paths_group
        from minflux_viewer.ui.settings.prefs_python_packages import build_python_packages_group

        root.addSpacing(8)
        self._plugin_paths_group = build_plugin_paths_group(w)
        root.addWidget(self._plugin_paths_group)

        root.addSpacing(8)
        self._python_packages_group = build_python_packages_group(w)
        root.addWidget(self._python_packages_group)

        root.addStretch()
        return w

    def _build_shortcuts_tab(self) -> QWidget:
        w = QWidget()
        root = QVBoxLayout(w)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(8)

        self._shortcut_table = QTableWidget(0, 2)
        self._shortcut_table.setHorizontalHeaderLabels(["Command", "Shortcut"])
        self._shortcut_table.verticalHeader().setVisible(False)
        header = self._shortcut_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        root.addWidget(self._shortcut_table, stretch=1)

        buttons = QHBoxLayout()
        add_btn = QPushButton("Add")
        add_btn.clicked.connect(self._add_shortcut_row)
        buttons.addWidget(add_btn)
        delete_btn = QPushButton("Delete selected")
        delete_btn.clicked.connect(self._delete_selected_shortcut_rows)
        buttons.addWidget(delete_btn)
        buttons.addStretch()
        root.addLayout(buttons)
        return w

    def _add_shortcut_row(self, command: str | None = None, sequence: str = "") -> None:
        row = self._shortcut_table.rowCount()
        self._shortcut_table.insertRow(row)

        command_combo = _NoWheelComboBox()
        for key, label in _SHORTCUT_LABELS.items():
            command_combo.addItem(label, key)
        if command:
            idx = command_combo.findData(command)
            if idx >= 0:
                command_combo.setCurrentIndex(idx)
        self._shortcut_table.setCellWidget(row, 0, command_combo)

        key_edit = QKeySequenceEdit()
        key_edit.setKeySequence(QKeySequence(sequence))
        key_edit.setMaximumWidth(220)
        self._shortcut_table.setCellWidget(row, 1, key_edit)

    def _delete_selected_shortcut_rows(self) -> None:
        selected = sorted({idx.row() for idx in self._shortcut_table.selectedIndexes()}, reverse=True)
        if not selected and self._shortcut_table.currentRow() >= 0:
            selected = [self._shortcut_table.currentRow()]
        for row in selected:
            self._shortcut_table.removeRow(row)

    def _build_attributes_tab(self) -> QWidget:
        outer = QWidget()
        root = QVBoxLayout(outer)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)
        self._attribute_checks: dict[str, QCheckBox] = {}
        self._computed_attribute_checks: dict[str, QCheckBox] = {}

        root.addWidget(self._section_label("Load raw MINFLUX attributes:"))

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        panel = QWidget()
        grid = QGridLayout(panel)
        grid.setHorizontalSpacing(18)
        grid.setVerticalSpacing(6)
        cols = 4
        for i, name in enumerate(_ATTRIBUTE_ORDER):
            cb = QCheckBox(name)
            cb.setToolTip(_attribute_tooltip(name))
            self._attribute_checks[name] = cb
            grid.addWidget(cb, i // cols, i % cols)
        scroll.setWidget(panel)
        root.addWidget(scroll)

        root.addWidget(self._section_label("Compute additional attributes:"))
        computed_panel = QWidget()
        computed_layout = QVBoxLayout(computed_panel)
        computed_layout.setContentsMargins(4, 0, 4, 0)
        computed_layout.setSpacing(4)
        for name, description in _COMPUTED_ATTRIBUTE_INFO:
            cb = QCheckBox(f"{name}: {description}")
            cb.setToolTip(f"{name}: {description}")
            self._computed_attribute_checks[name] = cb
            computed_layout.addWidget(cb)
        root.addWidget(computed_panel)
        return outer

    def _build_mbm_tab(self) -> QWidget:
        w = QWidget()
        root = QVBoxLayout(w)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        self._mbm_only_used = QCheckBox("only take beads that used by minflux measurement for drift correction")
        root.addWidget(self._mbm_only_used)

        min_row = QHBoxLayout()
        min_row.addWidget(QLabel("minimum"))
        self._mbm_min_locs = QSpinBox()
        self._mbm_min_locs.setRange(1, 1_000_000)
        self._mbm_min_locs.setValue(10)
        min_row.addWidget(self._mbm_min_locs)
        min_row.addWidget(QLabel("localization as a valid bead"))
        min_row.addStretch()
        root.addLayout(min_row)

        avg_row = QHBoxLayout()
        avg_row.addWidget(QLabel("use"))
        self._mbm_average_method = QComboBox()
        self._mbm_average_method.addItems(["mean", "median"])
        avg_row.addWidget(self._mbm_average_method)
        avg_row.addWidget(QLabel("value of the first"))
        self._mbm_average_count = QSpinBox()
        self._mbm_average_count.setRange(1, 1_000_000)
        self._mbm_average_count.setValue(10)
        avg_row.addWidget(self._mbm_average_count)
        avg_row.addWidget(QLabel("occurrence as average beads coordinates for a minflux measurement"))
        avg_row.addStretch()
        root.addLayout(avg_row)

        transform_row = QHBoxLayout()
        transform_row.addWidget(QLabel("expect"))
        self._mbm_transform_type = QComboBox()
        self._mbm_transform_type.addItems(_MBM_TRANSFORM_TYPES)
        transform_row.addWidget(self._mbm_transform_type)
        transform_row.addWidget(QLabel("transform for channel alignment"))
        transform_row.addStretch()
        root.addLayout(transform_row)

        align_row = QHBoxLayout()
        align_row.addWidget(QLabel("align to"))
        self._mbm_align_to = QComboBox()
        self._mbm_align_to.addItems(["first", "last"])
        align_row.addWidget(self._mbm_align_to)
        align_row.addWidget(QLabel("channel (dataset)"))
        align_row.addStretch()
        root.addLayout(align_row)

        root.addStretch()
        return w

    # ------------------------------------------------------------------
    # Layout helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _section_label(text: str) -> QLabel:
        lbl = QLabel(f"<b>{text}</b>")
        return lbl

    @staticmethod
    def _indent(widget: QWidget, px: int = 18) -> QHBoxLayout:
        row = QHBoxLayout()
        row.addSpacing(px)
        row.addWidget(widget)
        row.addStretch()
        return row

    @staticmethod
    def _form_row(label_text: str, inner: QHBoxLayout) -> QHBoxLayout:
        row = QHBoxLayout()
        lbl = QLabel(label_text)
        lbl.setMinimumWidth(110)
        row.addWidget(lbl)
        row.addLayout(inner, stretch=1)
        return row

    def _browse_row(
        self, browse_cb, *, file_mode: bool,
    ) -> tuple[QLineEdit, QHBoxLayout]:
        row = QHBoxLayout()
        edit = QLineEdit()
        row.addWidget(edit, stretch=1)
        btn = QPushButton("Browse…")
        btn.clicked.connect(browse_cb)
        row.addWidget(btn)
        return edit, row

    def _browse_paraview_exe(self) -> None:
        start = self._paraview_edit.text().strip() or str(Path.home())
        path, _ = QFileDialog.getOpenFileName(
            self, "Locate ParaView executable", start,
            "ParaView executable (paraview paraview.exe);;All files (*)",
        )
        if path:
            self._paraview_edit.setText(path)

    def _browse_temp_folder(self) -> None:
        start = self._temp_folder_edit.text().strip() or str(Path.home())
        path = QFileDialog.getExistingDirectory(
            self, "Choose temporary folder", start,
        )
        if path:
            self._temp_folder_edit.setText(path)

    def _open_recent_files_manager(self) -> None:
        # Operate on the draft's full remembered list; the edit is committed with
        # the rest of the prefs on Preferences OK (the main window then rebuilds
        # the recent-files menu).
        paths = list(self._draft.get("file", {}).get("recent_files", []) or [])
        dlg = RecentFilesDialog(paths, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._draft.setdefault("file", {})["recent_files"] = dlg.result_paths()

    def _on_estimate_z_scaling_factor_toggled(self, checked: bool) -> None:
        if checked:
            self._use_fixed_z_scaling_factor.blockSignals(True)
            self._use_fixed_z_scaling_factor.setChecked(False)
            self._use_fixed_z_scaling_factor.blockSignals(False)
            self._z_scaling_factor_spin.setEnabled(False)

    def _on_use_fixed_z_scaling_factor_toggled(self, checked: bool) -> None:
        if checked:
            self._estimate_z_scaling_factor.blockSignals(True)
            self._estimate_z_scaling_factor.setChecked(False)
            self._estimate_z_scaling_factor.blockSignals(False)
        self._z_scaling_factor_spin.setEnabled(checked)

    # ------------------------------------------------------------------
    # Data flow — draft ↔ widgets ↔ prefs
    # ------------------------------------------------------------------

    def _load_draft_into_widgets(self) -> None:
        f = self._draft["file"]
        d = self._draft["data"]
        p = self._draft["plot"]
        g = self._draft.get("plugin", {})
        s = self._draft.get("shortcuts", {})
        a = self._draft.get("attributes", {})
        t = self._draft.get("tracking", {})
        m = self._draft.get("mbm_handling", {})
        colors = normalize_color_preferences(self._draft.get("colors", {}))
        self._draft["colors"] = colors
        viewer = colors["viewer"]
        sync_custom_palette(self._draft)

        # File
        self._files_in_history.setValue(int(f.get("num_file_history", 5)))
        self._set_combo_data(self._msr_open_mode, f.get("msr_open_mode", "reader"))
        self._keep_last_folder.setChecked(bool(f.get("keep_last_folder", True)))
        self._confirm_overwrite.setChecked(bool(f.get("confirm_overwrite", True)))
        self._close_paraview.setChecked(bool(f.get("close_paraview_on_exit", True)))
        self._check_updates.setChecked(bool(f.get("check_updates_on_startup", False)))

        # Data
        self._coordinate_cache_percent.setValue(int(d.get(
            "coordinate_cache_percent", DEFAULT_PREFS["data"]["coordinate_cache_percent"])))
        self._operation_memory_percent.setValue(int(d.get(
            "operation_memory_percent", DEFAULT_PREFS["data"]["operation_memory_percent"])))
        self._background_job_limit.setValue(int(d.get(
            "background_job_limit", DEFAULT_PREFS["data"]["background_job_limit"])))
        self._only_valid.setChecked(bool(d.get("only_valid_locs", True)))
        self._enforce_z.setChecked(bool(d.get("enforce_min_z_range", True)))
        self._min_z_spin.setValue(float(d.get("min_z_range_nm", 5.0)))
        self._min_z_spin.setEnabled(self._enforce_z.isChecked())
        estimate_z_scaling_factor = bool(d.get("estimate_z_scaling_factor", False))
        use_fixed = bool(p.get("use_fixed_z_scaling_factor", False))
        self._estimate_z_scaling_factor.setChecked(estimate_z_scaling_factor)
        self._use_fixed_z_scaling_factor.setChecked(use_fixed)
        self._z_scaling_factor_spin.setValue(float(p.get("z_scaling_factor", 0.67)))
        self._z_scaling_factor_spin.setEnabled(use_fixed)
        self._compute_loc_prec.setChecked(bool(d.get("compute_loc_prec", False)))
        self._set_combo_data(self._loc_prec_method, d.get("loc_precision_method", "stddev"))
        self._loc_prec_method.setEnabled(self._compute_loc_prec.isChecked())
        self._compute_density.setChecked(bool(d.get("compute_local_density", False)))
        self._density_radius.setValue(float(d.get("local_density_radius", 100)))
        self._show_data_info.setChecked(bool(d.get("show_data_info", True)))
        self._show_dataset_manager.setChecked(bool(d.get("show_dataset_manager", False)))
        self._show_attr.setChecked(bool(d.get("show_attr_plot", True)))
        self._show_scatter.setChecked(bool(d.get("show_scatter", False)))
        self._show_hist.setChecked(bool(d.get("show_histogram", False)))
        self._show_render.setChecked(bool(d.get("show_render", False)))

        # Process
        self._process_page.load(self._draft)

        # Tracking
        self._tracking_precision_value.setValue(
            float(t.get("timestamp_precision_value", 1.0))
        )
        self._set_combo_data(
            self._tracking_precision_unit,
            t.get("timestamp_precision_unit", "us"),
        )
        self._tracking_materialize_attributes.setChecked(bool(
            t.get("materialize_analysis_attributes", False)))
        selected_tracking_attrs = set(t.get(
            "analysis_attributes", self._tracking_attribute_checks))
        for name, check in self._tracking_attribute_checks.items():
            check.setChecked(name in selected_tracking_attrs)
        self._set_combo_data(
            self._tracking_default_axis, t.get("default_axis_mode", "trace"))
        self._set_combo_data(
            self._tracking_default_projection, t.get("default_projection", "XY"))
        self._tracking_tail_fraction.setValue(
            100.0 * float(t.get("tail_fraction", 0.04)))
        self._tracking_tail_grow.setChecked(bool(t.get("tail_grow", False)))
        self._set_combo_data(
            self._tracking_tail_color_mode, t.get("tail_color_mode", "Channel"))
        self._tracking_tail_bands.setValue(int(t.get("tail_bands", 6)))
        self._tracking_tail_width.setValue(float(t.get("tail_width", 2.0)))
        self._tracking_tail_head_opacity.setValue(
            int(t.get("tail_head_opacity", 255)))
        self._tracking_tail_tip_opacity.setValue(
            int(t.get("tail_tip_opacity", 70)))
        self._set_combo_data(
            self._tracking_head_symbol, t.get("head_symbol", "star"))
        self._tracking_head_size.setValue(int(t.get("head_size", 7)))
        self._set_combo_data(
            self._tracking_backdrop_mode, t.get("backdrop_mode", "Render"))
        self._set_combo_data(
            self._tracking_backdrop_level, t.get("backdrop_level", "Normal"))
        self._tracking_playback_rate.setValue(
            float(t.get("playback_rate_hz", 10.0)))
        self._tracking_playback_loop.setChecked(bool(t.get("playback_loop", True)))
        self._tracking_role_displacement.setValue(
            float(t.get("role_displacement_nm", 25.0)))
        self._tracking_role_min_locs.setValue(
            int(t.get("role_min_median_locs", 5)))

        # When saving/exporting
        enabled_fmts = set(d.get("export_formats", _EXPORT_FORMAT_DEFAULTS))
        for key, cb in self._export_format_checks.items():
            cb.setChecked(key in enabled_fmts)
        content = set(d.get("export_content", ["raw", "snapshot"]))
        self._export_content_raw.setChecked("raw" in content)
        self._export_content_snapshot.setChecked("snapshot" in content)
        self._export_inc_attrs.setChecked(bool(d.get("export_include_attrs", True)))
        self._export_inc_derived.setChecked(bool(d.get("export_include_derived", False)))
        self._export_inc_recipe.setChecked(bool(d.get("export_include_recipe", True)))
        self._set_combo_data(self._export_filter_mode, d.get("export_filter_mode", "flag"))

        # Plot
        self._px_spin.setValue(float(p.get("render_pixel_size", 2)))
        self._set_combo(self._render_cmap_combo, p.get("render_cmap", "Hot"), _RENDER_CMAPS)
        self._set_combo_data(self._render_xy_origin_combo, p.get("render_xy_origin", "top_left"))
        self._set_combo_data(
            self._render_method_combo,
            p.get("render_method", RENDER_METHOD_DEFAULT),
        )
        self._set_combo(self._scatter_color_by_combo, p.get("scatter_color_by", "tid"),
                        _SCATTER_COLOR_BY_OPTIONS)
        self._set_combo(self._scatter_cmap_combo, p.get("scatter_cmap", "jet"), _SCATTER_CMAPS)
        self._set_combo_data(self._scatter_xy_origin_combo, p.get("scatter_xy_origin", "top_left"))
        self._attribute_data_color.set_rgba(viewer["attribute_data"])
        self._attribute_background_color.set_rgba(viewer["attribute_background"])
        self._histogram_data_color.set_rgba(viewer["histogram_data"])
        self._histogram_background_color.set_rgba(viewer["histogram_background"])
        self._roi_color.set_rgba(viewer["roi_edge"])
        self._roi_highlight_in_roi.setChecked(bool(p.get("roi_highlight_in_roi", True)))
        self._roi_sync_highlight.setChecked(bool(p.get("roi_sync_highlight", True)))
        self._roi_edge_size.setValue(int(p.get("roi_edge_size", 1)))
        self._roi_edit_widget_size.setValue(int(p.get("roi_edit_widget_size", 8)))
        self._filter_range_color.set_rgba(viewer["filter_range"])
        self._filter_bounds_color.set_rgba(viewer["filter_bounds"])
        self._filter_text_color.set_rgba(viewer["filter_text"])
        self._filter_bounds_size.setValue(int(p.get("filter_bounds_size", 1)))
        for button, color in zip(self._overlay_color_buttons, viewer["overlay"]):
            button.set_rgba(color)
        hist_values = set(p.get("histogram_values", DEFAULT_PREFS["plot"]["histogram_values"]))
        for mode, cb in self._hist_trace_checks.items():
            cb.setChecked(mode in hist_values)
        # A missing key means "all pooled modes" (the pre-preference behaviour);
        # an empty list is a real choice to show none.
        stored_iters = p.get("histogram_iterations", None)
        hist_iters = set(POOL_KEYS) if stored_iters is None else set(stored_iters)
        for key, cb in self._hist_iter_checks.items():
            cb.setChecked(key in hist_iters)

        self._temp_folder_edit.setText(f.get("temp_folder", ""))

        # Plugin
        self._paraview_edit.setText(f.get("paraview_path", ""))
        self._msr_remember.setChecked(bool(g.get("msr_remember_last", True)))
        self._msr_omit_names.setChecked(bool(g.get("msr_omit_long_file_names", True)))
        self._set_combo_data(self._msr_omit_position, g.get("msr_file_name_omit_position", "end"))
        self._msr_omit_position.setEnabled(self._msr_omit_names.isChecked())
        self._plugin_paths_group.load(self._draft)
        self._python_packages_group.load(self._draft)

        self._shortcut_table.setRowCount(0)
        for key, label in _SHORTCUT_LABELS.items():
            self._add_shortcut_row(key, str(s.get(key, "") or ""))

        enabled_attrs = set(a.get("enabled", []))
        for name, cb in self._attribute_checks.items():
            cb.setChecked(name in enabled_attrs)
        computed_attrs = {"siz" if name == "nLoc" else name for name in a.get("computed", [name for name, _ in _COMPUTED_ATTRIBUTE_INFO])}
        for name, cb in self._computed_attribute_checks.items():
            cb.setChecked(name in computed_attrs)

        self._mbm_only_used.setChecked(bool(m.get("only_used_for_drift_correction", False)))
        self._mbm_min_locs.setValue(int(m.get("minimum_localizations_per_bead", 10)))
        self._set_combo(self._mbm_average_method, m.get("average_method", "median"), ["mean", "median"])
        self._mbm_average_count.setValue(int(m.get("average_occurrence_count", 10)))
        self._set_combo(self._mbm_transform_type, m.get("transform_type", _MBM_TRANSFORM_TYPES[0]), _MBM_TRANSFORM_TYPES)
        self._set_combo(self._mbm_align_to, m.get("align_to_channel", "first"), ["first", "last"])

    def _viewer_color_widgets(self) -> dict:
        """Colour swatches keyed by their ``colors["viewer"]`` entry."""
        return {
            "attribute_data": self._attribute_data_color,
            "attribute_background": self._attribute_background_color,
            "histogram_data": self._histogram_data_color,
            "histogram_background": self._histogram_background_color,
            "roi_edge": self._roi_color,
            "filter_range": self._filter_range_color,
            "filter_bounds": self._filter_bounds_color,
            "filter_text": self._filter_text_color,
        }

    def _on_external_colors_changed(self, _payload=None) -> None:
        """Adopt a colour edit made elsewhere while this dialog is open.

        Rebasing the ``colors`` baseline as well as the draft is the point: an
        untouched subtree must not read as a change on OK, or this dialog would
        write its stale copy back over the other editor's work.
        """
        if self._syncing_colors:
            return
        self._syncing_colors = True
        try:
            colors = normalize_color_preferences(
                copy.deepcopy(self._state.prefs.get("colors", {}))
            )
            self._draft["colors"] = colors
            self._baseline["colors"] = copy.deepcopy(colors)
            viewer = colors["viewer"]
            for key, button in self._viewer_color_widgets().items():
                if key in viewer:
                    button.set_rgba(viewer[key])
            for button, color in zip(self._overlay_color_buttons, viewer["overlay"]):
                button.set_rgba(color)
        except (KeyError, RuntimeError):
            # Torn down, or a payload shape this build does not know: the merge
            # on OK stays correct without the refresh.
            pass
        finally:
            self._syncing_colors = False

    def _apply_widgets_to_draft(self) -> None:
        f = self._draft["file"]
        d = self._draft["data"]
        p = self._draft["plot"]
        g = self._draft.setdefault("plugin", {})
        s = self._draft.setdefault("shortcuts", {})
        a = self._draft.setdefault("attributes", {})
        t = self._draft.setdefault("tracking", {})
        m = self._draft.setdefault("mbm_handling", {})
        colors = normalize_color_preferences(self._draft.get("colors", {}))
        self._draft["colors"] = colors
        viewer = colors["viewer"]
        colors["custom_palette"] = custom_palette_rgba()

        # File
        f["num_file_history"] = int(self._files_in_history.value())
        f["msr_open_mode"] = self._msr_open_mode.currentData()
        f["keep_last_folder"] = bool(self._keep_last_folder.isChecked())
        f["confirm_overwrite"] = bool(self._confirm_overwrite.isChecked())
        f["close_paraview_on_exit"] = bool(self._close_paraview.isChecked())
        f["check_updates_on_startup"] = bool(self._check_updates.isChecked())

        # Data
        d["coordinate_cache_percent"] = self._coordinate_cache_percent.value()
        d["operation_memory_percent"] = self._operation_memory_percent.value()
        d["background_job_limit"] = self._background_job_limit.value()
        d["only_valid_locs"] = bool(self._only_valid.isChecked())
        d["enforce_min_z_range"] = bool(self._enforce_z.isChecked())
        d["min_z_range_nm"] = float(self._min_z_spin.value())
        d["estimate_z_scaling_factor"] = bool(self._estimate_z_scaling_factor.isChecked())
        p["use_fixed_z_scaling_factor"] = bool(self._use_fixed_z_scaling_factor.isChecked())
        p["z_scaling_factor"] = float(self._z_scaling_factor_spin.value())
        d["compute_loc_prec"] = bool(self._compute_loc_prec.isChecked())
        d["loc_precision_method"] = str(self._loc_prec_method.currentData() or "stddev")
        d["compute_local_density"] = bool(self._compute_density.isChecked())
        d["local_density_radius"] = float(self._density_radius.value())
        d["show_data_info"] = bool(self._show_data_info.isChecked())
        d["show_dataset_manager"] = bool(self._show_dataset_manager.isChecked())
        d["show_attr_plot"] = bool(self._show_attr.isChecked())
        d["show_scatter"] = bool(self._show_scatter.isChecked())
        d["show_histogram"] = bool(self._show_hist.isChecked())
        d["show_render"] = bool(self._show_render.isChecked())

        # Process
        self._process_page.save(self._draft)

        # Tracking
        t["timestamp_precision_value"] = float(
            self._tracking_precision_value.value()
        )
        t["timestamp_precision_unit"] = str(
            self._tracking_precision_unit.currentData() or "us"
        )
        t["materialize_analysis_attributes"] = bool(
            self._tracking_materialize_attributes.isChecked())
        t["analysis_attributes"] = [
            name for name, check in self._tracking_attribute_checks.items()
            if check.isChecked()
        ]
        t["default_axis_mode"] = str(
            self._tracking_default_axis.currentData() or "trace")
        t["default_projection"] = str(
            self._tracking_default_projection.currentData() or "XY")
        t["tail_fraction"] = float(self._tracking_tail_fraction.value()) / 100.0
        t["tail_grow"] = bool(self._tracking_tail_grow.isChecked())
        t["tail_color_mode"] = self._tracking_tail_color_mode.currentText()
        t["tail_bands"] = int(self._tracking_tail_bands.value())
        t["tail_width"] = float(self._tracking_tail_width.value())
        t["tail_head_opacity"] = int(self._tracking_tail_head_opacity.value())
        t["tail_tip_opacity"] = int(self._tracking_tail_tip_opacity.value())
        t["head_symbol"] = str(self._tracking_head_symbol.currentData() or "star")
        t["head_size"] = int(self._tracking_head_size.value())
        t["backdrop_mode"] = str(
            self._tracking_backdrop_mode.currentData() or "Render")
        t["backdrop_level"] = str(
            self._tracking_backdrop_level.currentData() or "Normal")
        t["playback_rate_hz"] = float(self._tracking_playback_rate.value())
        t["playback_loop"] = bool(self._tracking_playback_loop.isChecked())
        t["role_displacement_nm"] = float(
            self._tracking_role_displacement.value())
        t["role_min_median_locs"] = int(self._tracking_role_min_locs.value())

        # When saving/exporting
        d["export_formats"] = [k for k, cb in self._export_format_checks.items()
                               if cb.isChecked()]
        content = []
        if self._export_content_raw.isChecked():
            content.append("raw")
        if self._export_content_snapshot.isChecked():
            content.append("snapshot")
        d["export_content"] = content
        d["export_include_attrs"] = bool(self._export_inc_attrs.isChecked())
        d["export_include_derived"] = bool(self._export_inc_derived.isChecked())
        d["export_include_recipe"] = bool(self._export_inc_recipe.isChecked())
        d["export_filter_mode"] = str(self._export_filter_mode.currentData() or "flag")

        # Plot
        p["render_pixel_size"] = float(self._px_spin.value())
        p["render_cmap"] = self._render_cmap_combo.currentText()
        p["render_xy_origin"] = str(self._render_xy_origin_combo.currentData() or "top_left")
        p["render_method"] = str(
            self._render_method_combo.currentData() or RENDER_METHOD_DEFAULT
        )
        p["scatter_color_by"] = self._scatter_color_by_combo.currentText()
        p["scatter_cmap"] = self._scatter_cmap_combo.currentText()
        p["scatter_xy_origin"] = str(self._scatter_xy_origin_combo.currentData() or "top_left")
        viewer["attribute_data"] = list(self._attribute_data_color.rgba())
        viewer["attribute_background"] = list(self._attribute_background_color.rgba())
        viewer["histogram_data"] = list(self._histogram_data_color.rgba())
        viewer["histogram_background"] = list(self._histogram_background_color.rgba())
        viewer["roi_edge"] = list(self._roi_color.rgba())
        p["roi_highlight_in_roi"] = bool(self._roi_highlight_in_roi.isChecked())
        p["roi_sync_highlight"] = bool(self._roi_sync_highlight.isChecked())
        p["roi_edge_size"] = int(self._roi_edge_size.value())
        p["roi_edit_widget_size"] = int(self._roi_edit_widget_size.value())
        viewer["filter_range"] = list(self._filter_range_color.rgba())
        viewer["filter_bounds"] = list(self._filter_bounds_color.rgba())
        viewer["filter_text"] = list(self._filter_text_color.rgba())
        p["filter_bounds_size"] = int(self._filter_bounds_size.value())
        viewer["overlay"] = [list(button.rgba()) for button in self._overlay_color_buttons]
        # Order follows _HIST_TRACE_VALUES / POOL_KEYS, which is the order the
        # histogram dropdowns use.
        hist_values = [
            mode for mode, _label in _HIST_TRACE_VALUES
            if self._hist_trace_checks[mode].isChecked()
        ]
        # Unchecking every trace read-out would leave the "As" dropdown with only
        # "per loc"; keep the mean so a trace-wise attribute still has a read-out.
        p["histogram_values"] = hist_values or ["trace mean"]
        # An empty pooled list is allowed: "Iter" then offers only `last` and the
        # individual iterations.
        p["histogram_iterations"] = [
            key for key in POOL_KEYS if self._hist_iter_checks[key].isChecked()
        ]

        f["temp_folder"] = self._temp_folder_edit.text().strip()

        # Plugin
        f["paraview_path"] = self._paraview_edit.text().strip()
        g["msr_remember_last"] = bool(self._msr_remember.isChecked())
        g["msr_omit_long_file_names"] = self._msr_omit_names.isChecked()
        g["msr_file_name_omit_position"] = self._msr_omit_position.currentData()
        self._plugin_paths_group.save(self._draft)
        self._python_packages_group.save(self._draft)

        s.clear()
        for command in _SHORTCUT_LABELS:
            s[command] = ""
        for row in range(self._shortcut_table.rowCount()):
            command_widget = self._shortcut_table.cellWidget(row, 0)
            key_widget = self._shortcut_table.cellWidget(row, 1)
            if not isinstance(command_widget, QComboBox) or not isinstance(key_widget, QKeySequenceEdit):
                continue
            command = command_widget.currentData()
            sequence = key_widget.keySequence().toString(QKeySequence.SequenceFormat.PortableText)
            if command and sequence:
                s[str(command)] = sequence

        a["enabled"] = [
            name for name in _ATTRIBUTE_ORDER
            if self._attribute_checks[name].isChecked()
        ]
        a["computed"] = [
            name for name, _description in _COMPUTED_ATTRIBUTE_INFO
            if self._computed_attribute_checks[name].isChecked()
        ]

        m["only_used_for_drift_correction"] = bool(self._mbm_only_used.isChecked())
        m["minimum_localizations_per_bead"] = int(self._mbm_min_locs.value())
        m["average_method"] = self._mbm_average_method.currentText()
        m["average_occurrence_count"] = int(self._mbm_average_count.value())
        m["transform_type"] = self._mbm_transform_type.currentText()
        m["align_to_channel"] = self._mbm_align_to.currentText()

    @staticmethod
    def _set_combo(combo: QComboBox, value: str, options: list[str]) -> None:
        """Case-insensitive match; falls back to the first option."""
        for i, opt in enumerate(options):
            if opt.lower() == str(value).lower():
                combo.setCurrentIndex(i)
                return
        combo.setCurrentIndex(0)

    @staticmethod
    def _set_combo_data(combo: QComboBox, value: str) -> None:
        for i in range(combo.count()):
            if str(combo.itemData(i)).lower() == str(value).lower():
                combo.setCurrentIndex(i)
                return
        combo.setCurrentIndex(0)

    # ------------------------------------------------------------------
    # Accept / Reset
    # ------------------------------------------------------------------

    def _accept(self) -> None:
        previous_colors = copy.deepcopy(self._state.prefs.get("colors", {}))
        self._apply_widgets_to_draft()
        # ⚠ Write only what this dialog changed, never `state.prefs = self._draft`.
        # The draft is a snapshot taken when the dialog opened; assigning it
        # wholesale reverts everything the rest of the application wrote in the
        # meantime — recent files, custom colormaps, the colour registry,
        # per-dialog settings — silently and unrecoverably. Modality used to
        # hide that; the dialog is modeless now, so the merge is what keeps it
        # correct. See core/app_state.py::merge_pref_changes.
        merge_pref_changes(self._state.prefs, self._baseline, self._draft)
        self._state.save_prefs()
        self._state.notify_color_preferences_changed(previous_colors)
        self._state.log("Preferences saved.")
        self.accept()

    def _reset_current_tab(self) -> None:
        idx = self._stack.currentIndex()
        keys = self._page_keys[idx] if 0 <= idx < len(self._page_keys) else []
        for k in keys:
            if k in DEFAULT_PREFS:
                self._draft[k] = copy.deepcopy(DEFAULT_PREFS[k])
                # Preserve recent files when resetting File tab
                if k == "file":
                    self._draft["file"]["recent_files"] = self._state.prefs.get(
                        "file", {}
                    ).get("recent_files", [])
        self._load_draft_into_widgets()
