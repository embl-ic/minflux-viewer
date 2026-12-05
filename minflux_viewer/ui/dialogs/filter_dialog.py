"""
minflux_viewer.ui.dialogs.filter_dialog
==================================
Filter dialog — port of ``dialog_filter.mlapp``.

A table of filter rows.  Each row specifies:
  enabled | attribute | aggregation mode | iteration | [ min  max ]
where each bracket shows (and toggles) whether that bound itself passes.

Filters are combined with logical AND.  The result is written to
``dataset.filter_mask`` and ``state.notify_filter_changed`` announces it.

Filters can be saved to / loaded from JSON (same format as the MATLAB app).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PyQt6.QtCore import QEvent, QObject, Qt, QTimer
from PyQt6.QtGui import QDragEnterEvent, QDropEvent, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QTableWidget,
    QVBoxLayout,
    QWidget,
)

from minflux_viewer.core.app_state import AppState
from minflux_viewer.core.attributes import is_trace_wise_attribute, plot_attribute_names
from minflux_viewer.core.filter_io import inclusive_flag, is_filter_json_file
from minflux_viewer.core.filter_io import load_filter_json as load_filter_json_file
from minflux_viewer.core.filter_io import save_filter_json as save_filter_json_file
from minflux_viewer.core.iteration import (
    filter_iteration_labels,
    iteration_selector_label,
    last_label,
    parse_iteration_label,
)
from minflux_viewer.core.loader_raw_access import (
    attr_values_for_selection,
    effective_iteration_for_attr,
)
from minflux_viewer.ui.common.dataset_binding import (
    DatasetIndex,
    event_index,
    window_dataset_index,
    window_draws_dataset,
)
from minflux_viewer.ui.widgets.attribute_help import apply_attribute_tooltips
from minflux_viewer.utils.filters import AGG_MODES, FLOAT_RESULT_MODES, trace_agg_func

#: Same set, same order as the histogram's "As" dropdown — a view the user can
#: author in the histogram must be expressible as a filter.
_AGG_MODES = list(AGG_MODES)
#: Read-outs that return an actual data value (not a derived statistic), so an
#: integral source attribute keeps integral bounds.
_VALUE_PRESERVING_MODES = frozenset(
    {"per loc"} | (set(AGG_MODES) - set(FLOAT_RESULT_MODES) - {"per loc"})
)
_FILTER_ATTR_PRIORITY = ("idx", "efo", "cfr", "siz", "tim", "tid", "sta", "itr")

_ITER_TOOLTIP = (
    "Which loop iteration the bound applies to.\n"
    "last (Nth) — the localization's final valid iteration.\n"
    "kth — that single iteration's raw value.\n"
    "all [sum] / all [average] — pooled over every iteration of the localization.\n"
    "cfr / efc default to the iteration they are actually measured at."
)
# Column indices. The bracket columns frame Min and Max, so a row reads as the
# interval it keeps: [ 0.1  0.8 ) keeps 0.1 <= value < 0.8.
_COL_ENABLED = 0
_COL_ATTR    = 1
_COL_MODE    = 2
_COL_ITER    = 3
_COL_MIN_INC = 4
_COL_MIN     = 5
_COL_MAX     = 6
_COL_MAX_INC = 7
_COL_DISPLAY = 8
_COL_DELETE  = 9
_NCOLS       = 10


class SmartBoundsSpinBox(QDoubleSpinBox):
    """Filter-bound spin box with data-type-aware display and stepping."""

    _SCI_LOW = 1e-3
    _SCI_HIGH = 1e6

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._kind = "float"
        self._data_min = 0.0
        self._data_max = 1.0
        self.setRange(-1e15, 1e15)
        self.configure(value=0.0, values=None, mode="per loc")

    def configure(
        self,
        *,
        value: float | None = None,
        values: np.ndarray | None = None,
        data_min: float | None = None,
        data_max: float | None = None,
        mode: str = "per loc",
    ) -> None:
        if values is not None:
            arr = np.asarray(values)
            finite = arr[np.isfinite(arr.astype(float, copy=False))] if arr.size else np.asarray([], dtype=float)
            if finite.size:
                data_min = float(np.nanmin(finite.astype(float, copy=False)))
                data_max = float(np.nanmax(finite.astype(float, copy=False)))
            self._kind = self._infer_kind(arr, mode)
        else:
            self._kind = "float" if mode in FLOAT_RESULT_MODES else self._kind

        if data_min is not None:
            self._data_min = float(data_min)
        if data_max is not None:
            self._data_max = float(data_max)
        lo, hi = sorted((self._data_min, self._data_max))
        span = max(abs(hi - lo), abs(lo), abs(hi), 1.0)
        # A lower threshold may exceed every value (e.g. all traces have fewer
        # than ten points). Preserve it so the filter correctly rejects them all.
        self.setRange(min(lo - span, value) if value is not None else lo - span,
                      max(hi + span, value) if value is not None else hi + span)
        self._apply_display_rules()
        if value is not None:
            self.setValue(float(value))
        self.setSingleStep(self._smart_step())

    def textFromValue(self, value: float) -> str:  # noqa: N802 - Qt API
        if self._kind == "bool":
            return str(int(round(max(0.0, min(1.0, value)))))
        if self._kind == "int":
            return str(int(round(value)))
        return self._format_float(float(value))

    def valueFromText(self, text: str) -> float:  # noqa: N802 - Qt API
        text = text.strip().replace(",", "")
        try:
            if self._kind in {"bool", "int"}:
                return float(int(round(float(text))))
            return float(text)
        except Exception:
            return float(self.value())

    def stepBy(self, steps: int) -> None:  # noqa: N802 - Qt API
        value = float(self.value()) + int(steps) * float(self.singleStep())
        if self._kind == "bool":
            value = max(0.0, min(1.0, round(value)))
        elif self._kind == "int":
            value = round(value)
        self.setValue(value)

    def _apply_display_rules(self) -> None:
        if self._kind == "bool":
            self.setDecimals(0)
            self.setRange(0.0, 1.0)
        elif self._kind == "int":
            self.setDecimals(0)
        else:
            # Preserve exact floating-point endpoints: rounding a data minimum
            # up or maximum down can exclude it even with inclusive bounds.
            # Qt supports 323 decimal places; textFromValue controls display.
            self.setDecimals(323)

    def _smart_step(self) -> float:
        if self._kind == "bool":
            return 1.0
        lo, hi = sorted((float(self._data_min), float(self._data_max)))
        span = abs(hi - lo)
        if not math.isfinite(span) or span <= 0.0:
            span = max(abs(float(self.value())), abs(lo), abs(hi), 1.0)
        exponent = math.floor(math.log10(span)) - 1 if span > 0.0 else -2
        step = 10.0 ** exponent
        if self._kind == "int":
            return float(max(1, int(round(step))))
        return float(step)

    @classmethod
    def _infer_kind(cls, values: np.ndarray, mode: str) -> str:
        if mode in FLOAT_RESULT_MODES:
            return "float"
        if values.dtype.kind == "b":
            return "bool"
        # min/max/1st/last return an actual data value, so they keep the source
        # attribute's integer-ness.
        if values.dtype.kind in {"i", "u"} and mode in _VALUE_PRESERVING_MODES:
            return "int"
        return "float"

    @classmethod
    def _format_float(cls, value: float) -> str:
        if not math.isfinite(value):
            return str(value)
        abs_value = abs(value)
        if abs_value != 0.0 and (abs_value < cls._SCI_LOW or abs_value >= cls._SCI_HIGH):
            return f"{value:.3e}"
        return f"{value:.3f}"


def _bound_inclusive(spin: QObject | None) -> bool:
    """Whether a Min/Max cell's own value passes (its ``"inclusive"`` property;
    unset = inclusive). Callers skip rows with a missing cell; ``None`` is
    accepted only because ``cellWidget`` is typed optional."""
    value = None if spin is None else spin.property("inclusive")
    return True if value is None else bool(value)


class _BoundBracket(QPushButton):
    """``[`` / ``(`` beside Min, ``]`` / ``)`` beside Max: shows and toggles
    whether that bound's own value passes.

    The flag has ONE home, the ``"inclusive"`` property of the bound's
    :class:`SmartBoundsSpinBox`, which the filter spec, the preset file and the
    histogram edit all read. This button holds no state of its own. It watches
    the property through an event filter -- a dynamic-property change arrives
    as an event even while the spin box's signals are blocked -- so every
    writer (Auto, a loaded preset, the histogram's Update/Finish) shows here
    without having to remember to refresh it.
    """

    def __init__(self, spin: SmartBoundsSpinBox, side: str, on_toggled) -> None:
        super().__init__()
        self._spin = spin
        self._side = side                     # "min" | "max"
        self.setFixedWidth(26)
        self.setAutoDefault(False)
        self.setDefault(False)
        font = self.font()
        font.setBold(True)
        self.setFont(font)
        spin.installEventFilter(self)
        self.clicked.connect(lambda _checked=False: self._toggle(on_toggled))
        self._refresh()

    def _toggle(self, on_toggled) -> None:
        self._spin.setProperty("inclusive", not _bound_inclusive(self._spin))
        on_toggled()

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 - Qt API
        if (obj is self._spin and event.type() == QEvent.Type.DynamicPropertyChange
                and bytes(event.propertyName()) == b"inclusive"):
            self._refresh()
        return False

    def _refresh(self) -> None:
        inclusive = _bound_inclusive(self._spin)
        name, rel_in, rel_ex = (("Min", "≥", ">") if self._side == "min"
                                else ("Max", "≤", "<"))
        if self._side == "min":
            self.setText("[" if inclusive else "(")
        else:
            self.setText("]" if inclusive else ")")
        state = "inclusive" if inclusive else "exclusive"
        rel = rel_in if inclusive else rel_ex
        verb = "passes" if inclusive else "is filtered out"
        other = "exclude" if inclusive else "include"
        self.setToolTip(f"{name} is {state}: a value equal to {name} {verb} "
                        f"(value {rel} {name}).\nClick to {other} it.")


class FilterDialog(QDialog):
    """Non-modal filter management dialog."""

    # The window's dataset key, read and set as a position (None once the
    # dataset has closed). See ui/common/dataset_binding.py.
    _dataset_idx = DatasetIndex()

    def __init__(
        self,
        state: AppState,
        parent: QWidget | None = None,
        *,
        dataset_idx: int | None = None,
    ) -> None:
        super().__init__(parent)
        self._state = state
        self._dataset_idx = dataset_idx if dataset_idx is not None else state.active_idx
        self._applying = False

        self.setWindowTitle("Filter")
        self.setWindowFlags(Qt.WindowType.Window)
        self.resize(940, 360)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)

        # Single-shot timer — debounces rapid edits (spinners) before applying.
        self._apply_timer = QTimer(self)
        self._apply_timer.setSingleShot(True)
        self._apply_timer.timeout.connect(self._apply_all)
        self._view_shortcuts: dict[str, QShortcut] = {}

        self._build_ui()
        self._populate_attr_lists()
        self._restore_saved_filter_specs()
        # View-opening shortcuts (Ctrl+1/2/3, Ctrl+R, Ctrl+D) are now handled
        # application-wide by the main window (ApplicationShortcut) and fire from
        # this dialog too. A per-dialog QShortcut for the same keys would be an
        # *ambiguous* overload (Qt then fires neither), so it is not installed.

        # Accept JSON filter files dropped anywhere on the dialog.
        # The table widget must not intercept drops, or they won't reach here.
        self.setAcceptDrops(True)
        self._table.setAcceptDrops(False)
        self._table.viewport().setAcceptDrops(False)

        state.dataset_events.active_changed.connect(self._on_active_changed)
        state.dataset_events.attributes_changed.connect(self._on_attributes_changed)

    def _on_attributes_changed(self, idx) -> None:
        idx = event_index(self._state, idx)
        if idx is None:
            return
        if idx == self._dataset_idx:
            self._populate_attr_lists()

    @property
    def dataset_idx(self) -> int | None:
        return self._dataset_idx

    def _dataset(self):
        if self._dataset_idx is None:
            return None
        if not (self._dataset_idx is not None and 0 <= self._dataset_idx < len(self._state.datasets)):
            return None
        return self._state.datasets[self._dataset_idx]

    def _install_view_shortcuts(self) -> None:
        """Open plot/render windows for the dataset owned by this filter dialog."""
        defaults = {
            "attribute_plot": "Ctrl+1",
            "attribute_histogram": "Ctrl+2",
            "scatter_plot": "Ctrl+3",
            "render": "Ctrl+R",
            "dataset_manager": "Ctrl+D",
        }
        shortcuts = self._state.prefs.get("shortcuts", {})
        for command, fallback in defaults.items():
            seq = str(shortcuts.get(command, fallback) or fallback)
            shortcut = QShortcut(QKeySequence(seq), self)
            shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
            shortcut.activated.connect(lambda cmd=command: self._open_associated_view(cmd))
            self._view_shortcuts[command] = shortcut

    def _open_associated_view(self, command: str) -> None:
        idx = self._dataset_idx
        if idx is None or not (0 <= idx < len(self._state.datasets)):
            return
        main = self._main_window()
        if main is None:
            return
        self._state.set_active(idx)
        if command == "dataset_manager":
            main._show_dataset_manager()
            return
        if command == "attribute_plot":
            win = main._show_attr_plot(idx)
        elif command == "attribute_histogram":
            win = main._show_histogram(idx)
        elif command == "scatter_plot":
            win = self._show_overlay_aware_window(
                main,
                idx,
                window_attr="_scatter_windows",
                show_method="_show_scatter",
            )
        elif command == "render":
            win = self._show_overlay_aware_window(
                main,
                idx,
                window_attr="_render_windows",
                show_method="_show_render",
            )
        else:
            return
        if win is not None:
            try:
                win.show()
                win.raise_()
                win.activateWindow()
            except Exception:
                pass

    def _show_overlay_aware_window(self, main, idx: int, *, window_attr: str, show_method: str):
        group_indices = self._overlay_group_indices(idx)
        if len(group_indices) <= 1:
            return getattr(main, show_method)(idx)

        win = self._find_group_window(main, group_indices, idx, window_attr)
        if win is None:
            win = getattr(main, show_method)(group_indices[0])
        self._activate_window_channel(win, idx)
        return win

    def _overlay_group_indices(self, idx: int) -> list[int]:
        try:
            from minflux_viewer.core.overlay import overlay_members

            members = overlay_members(self._state, idx)
        except Exception:
            members = []
        return [int(member_idx) for member_idx, _ds in members] or [idx]

    def _find_group_window(self, main, group_indices: list[int], target_idx: int, window_attr: str):
        group_set = set(group_indices)
        mapping = getattr(main, window_attr, {})
        for win in list(mapping.values()):
            try:
                if window_draws_dataset(win, self._state, target_idx):
                    return win
                win_idx = window_dataset_index(win)
                if win_idx is not None and win_idx in group_set:
                    return win
            except RuntimeError:
                continue
            except Exception:
                continue
        return None

    def _activate_window_channel(self, win, idx: int) -> None:
        if win is None or not (0 <= idx < len(self._state.datasets)):
            return
        try:
            if window_draws_dataset(win, self._state, idx):
                if hasattr(win, "_idx"):
                    win._idx = idx
                if hasattr(win, "_dataset_idx"):
                    win._dataset_idx = idx
                self._state.set_active(idx)
                if hasattr(win, "_update_overlay_title"):
                    win._update_overlay_title()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        # ── Dataset label ─────────────────────────────────────────
        self._ds_label = QLabel("No data loaded.")
        self._ds_label.setStyleSheet("font-weight: bold;")
        root.addWidget(self._ds_label)

        # ── Filter table ──────────────────────────────────────────
        self._table = QTableWidget(0, _NCOLS)
        self._table.setHorizontalHeaderLabels(
            ["On", "Attribute", "Mode", "Iter", "", "Min", "Max", "", "", ""]
        )
        hh = self._table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(_COL_ENABLED, QHeaderView.ResizeMode.Fixed)
        hh.setSectionResizeMode(_COL_MIN_INC, QHeaderView.ResizeMode.Fixed)
        hh.setSectionResizeMode(_COL_MAX_INC, QHeaderView.ResizeMode.Fixed)
        hh.setSectionResizeMode(_COL_DISPLAY, QHeaderView.ResizeMode.Fixed)
        hh.setSectionResizeMode(_COL_DELETE,  QHeaderView.ResizeMode.Fixed)
        hh.setStretchLastSection(False)
        self._table.setColumnWidth(_COL_ENABLED, 36)
        self._table.setColumnWidth(_COL_ATTR,   170)
        self._table.setColumnWidth(_COL_MODE,   130)
        self._table.setColumnWidth(_COL_ITER,   120)
        self._table.setColumnWidth(_COL_MIN_INC, 30)
        self._table.setColumnWidth(_COL_MIN,    130)
        self._table.setColumnWidth(_COL_MAX,    130)
        self._table.setColumnWidth(_COL_MAX_INC, 30)
        self._table.setColumnWidth(_COL_DISPLAY, 36)
        self._table.setColumnWidth(_COL_DELETE,  36)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.verticalHeader().setVisible(False)
        self._table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        root.addWidget(self._table)

        # ── Button row ────────────────────────────────────────────
        bar = QHBoxLayout()

        add_btn = QPushButton("Add filter row")
        add_btn.setAutoDefault(False)
        add_btn.setDefault(False)
        add_btn.clicked.connect(lambda _checked=False: self._add_row())
        bar.addWidget(add_btn)

        all_on_btn = QPushButton("All filters On")
        all_on_btn.setAutoDefault(False)
        all_on_btn.setDefault(False)
        all_on_btn.setToolTip(
            "Tick every filter row, then apply. The rows themselves are kept.")
        all_on_btn.clicked.connect(lambda _checked=False: self._set_all_rows_enabled(True))
        bar.addWidget(all_on_btn)

        all_off_btn = QPushButton("All filters Off")
        all_off_btn.setAutoDefault(False)
        all_off_btn.setDefault(False)
        all_off_btn.setToolTip(
            "Untick every filter row, then apply. The rows are kept, so any of "
            "them can be switched back on individually.")
        all_off_btn.clicked.connect(lambda _checked=False: self._set_all_rows_enabled(False))
        bar.addWidget(all_off_btn)

        self._auto_btn = QPushButton("Auto")
        self._auto_btn.setAutoDefault(False)
        self._auto_btn.setDefault(False)
        self._auto_btn.clicked.connect(lambda _checked=False: self._apply_auto_rules())
        bar.addWidget(self._auto_btn)
        self._refresh_auto_tooltip()

        bar.addStretch()

        save_btn = QPushButton("Save")
        save_btn.setAutoDefault(False)
        save_btn.setDefault(False)
        save_btn.clicked.connect(self._save_json)
        bar.addWidget(save_btn)

        load_btn = QPushButton("Load")
        load_btn.setAutoDefault(False)
        load_btn.setDefault(False)
        load_btn.clicked.connect(lambda _checked=False: self.load_filter_json())
        bar.addWidget(load_btn)

        root.addLayout(bar)

        # ── Info label ────────────────────────────────────────────
        self._info = QLabel("")
        self._info.setStyleSheet("color: gray; font-size: 11px;")
        root.addWidget(self._info)

    # ------------------------------------------------------------------
    # Row management
    # ------------------------------------------------------------------

    def _populate_attr_lists(self) -> None:
        ds = self._dataset()
        if ds is None:
            self._ds_label.setText("No Dataset Loaded")
            self._numeric_attrs: list[str] = []
            return

        self._ds_label.setText(f"Dataset: {ds.name}")
        self._numeric_attrs = plot_attribute_names(ds, self._state.prefs, exclude=("ftr",))
        self._numeric_attrs = _prioritize_filter_attrs(self._numeric_attrs)
        # Refresh combos in existing rows
        for row in range(self._table.rowCount()):
            combo = self._table.cellWidget(row, _COL_ATTR)
            if isinstance(combo, QComboBox):
                old = combo.currentText()
                combo.blockSignals(True)
                combo.clear()
                combo.addItems(self._numeric_attrs)
                if old in self._numeric_attrs:
                    combo.setCurrentText(old)
                combo.blockSignals(False)
                apply_attribute_tooltips(combo)
                self._enforce_trace_mode(row)
            self._repopulate_iter_combo(row)

    def _restore_saved_filter_specs(self) -> None:
        """Rebuild active table rows from the dataset's persisted filter state."""
        ds = self._dataset()
        if ds is None:
            return
        specs = ds.state.get("filter_specs") or []
        if not isinstance(specs, (list, tuple)):
            return
        restored = 0
        missing: list[str] = []
        for spec in specs:
            if not isinstance(spec, dict):
                continue
            attr = str(spec.get("attribute") or "")
            if not attr or attr not in self._numeric_attrs:
                if attr and attr not in missing:
                    missing.append(attr)
                continue
            try:
                lo = float(spec.get("lo", 0.0))
                hi = float(spec.get("hi", 1.0))
            except (TypeError, ValueError):
                continue
            self._add_row(
                attr=attr,
                mode=str(spec.get("mode") or "per loc"),
                lo=lo,
                hi=hi,
                enabled=True,
                min_inclusive=bool(spec.get("lo_inc", True)),
                max_inclusive=bool(spec.get("hi_inc", True)),
                auto_range=False,
                itr=spec.get("itr"),
            )
            restored += 1
        self._update_info()
        if missing:
            warning = (
                "Saved filter rows unavailable: " + ", ".join(missing) + "."
            )
            self._info.setText(f"{self._info.text()}  {warning}")
            self._info.setToolTip(warning)
        elif restored:
            self._info.setToolTip(f"Restored {restored} saved filter row(s).")

    # ------------------------------------------------------------------
    # Iteration column helpers
    # ------------------------------------------------------------------

    def _num_itr(self) -> int:
        ds = self._dataset()
        if ds is None:
            return 1
        return max(1, int(ds.metadata.get("raw_num_itr", ds.prop.num_itr or 1)))

    def _default_iter_label(self, attr: str) -> str:
        """Default ``Iter`` label for *attr*: its effective iteration for cfr/efc
        (where the value is actually measured), otherwise ``last (Nth)``.

        This is also the semantics a legacy filter file — one saved before the
        column existed — is loaded with.
        """
        ds = self._dataset()
        n_itr = self._num_itr()
        eff = effective_iteration_for_attr(ds, attr) if ds is not None else None
        if eff is not None:
            label = iteration_selector_label(int(eff), n_itr)
            if label in filter_iteration_labels(n_itr):
                return label
        return last_label(n_itr)

    def _repopulate_iter_combo(self, row: int) -> None:
        """Rebuild a row's ``Iter`` choices for the current dataset, keeping the
        selection when it still exists."""
        combo = self._table.cellWidget(row, _COL_ITER)
        attr_combo = self._table.cellWidget(row, _COL_ATTR)
        if not isinstance(combo, QComboBox):
            return
        labels = filter_iteration_labels(self._num_itr())
        old = combo.currentText()
        combo.blockSignals(True)
        combo.clear()
        combo.addItems(labels)
        if old in labels:
            combo.setCurrentText(old)
        else:
            attr = attr_combo.currentText() if isinstance(attr_combo, QComboBox) else ""
            combo.setCurrentText(self._default_iter_label(attr))
        combo.blockSignals(False)

    def _row_iteration(self, row: int) -> str | int:
        """The iteration selector to persist for *row*.

        The dropdown shows concrete iterations, but a cfr/efc row sitting on its
        *measured* iteration is stored as the semantic ``"effective"`` so the
        filter stays reproducible on a dataset with a different sequence — the
        same token a legacy (column-less) filter file resolves to.
        """
        combo = self._table.cellWidget(row, _COL_ITER)
        attr_combo = self._table.cellWidget(row, _COL_ATTR)
        if not isinstance(combo, QComboBox):
            return "last"
        sel, _render = parse_iteration_label(combo.currentText())
        attr = attr_combo.currentText() if isinstance(attr_combo, QComboBox) else ""
        ds = self._dataset()
        eff = effective_iteration_for_attr(ds, attr) if ds is not None else None
        if eff is not None and isinstance(sel, int) and int(sel) == int(eff):
            return "effective"
        return sel

    def _set_row_iteration(self, row: int, itr: str | int | None, attr: str) -> None:
        """Select the label matching a stored/loaded selector; fall back to the
        attribute's default when it is absent or does not apply here."""
        combo = self._table.cellWidget(row, _COL_ITER)
        if not isinstance(combo, QComboBox):
            return
        sel = itr
        if isinstance(sel, str) and sel.strip().lower() == "effective":
            eff = effective_iteration_for_attr(self._dataset(), attr)
            sel = int(eff) if eff is not None else "last"
        label = iteration_selector_label(sel, self._num_itr()) if sel is not None else ""
        if not label or combo.findText(label) < 0:
            label = self._default_iter_label(attr)
        combo.blockSignals(True)
        combo.setCurrentText(label)
        combo.blockSignals(False)

    def _on_row_selection_changed(self, row: int) -> None:
        """Iter changed: the value space changed, so re-derive the bounds from
        the new data range (as an attribute change does) and apply."""
        attr_combo = self._table.cellWidget(row, _COL_ATTR)
        attr = attr_combo.currentText() if isinstance(attr_combo, QComboBox) else ""
        self._auto_fill_range(attr, row)
        self._table.resizeColumnsToContents()
        self._apply_all()

    def _add_row(self, attr: str = "efo", mode: str = "per loc",
                 lo: float = 0.0, hi: float = 1.0, enabled: bool = False,
                 min_inclusive: bool = True, max_inclusive: bool = True,
                 auto_range: bool = True, itr: str | int | None = None) -> None:
        row = self._table.rowCount()
        self._table.insertRow(row)

        # Enabled checkbox — block signals during setup to avoid spurious applies
        chk = QCheckBox()
        chk.setStyleSheet("margin-left: 8px;")
        chk.blockSignals(True)
        chk.setChecked(enabled)
        chk.blockSignals(False)
        chk.stateChanged.connect(self._apply_all)
        self._table.setCellWidget(row, _COL_ENABLED, chk)

        # Attribute combo
        attr_combo = QComboBox()
        attr_combo.blockSignals(True)
        attr_combo.addItems(self._numeric_attrs)
        apply_attribute_tooltips(attr_combo)
        if attr in self._numeric_attrs:
            attr_combo.setCurrentText(attr)
        elif self._numeric_attrs:
            attr_combo.setCurrentIndex(0)
        attr_combo.blockSignals(False)
        # Each handler looks its row up when it fires: a row index captured
        # here goes stale as soon as a row above it is deleted, and would then
        # act on the wrong row (or on none).
        attr_combo.currentTextChanged.connect(
            lambda text, w=attr_combo: self._with_row(w, _COL_ATTR, self._on_row_attr_changed, text))
        self._table.setCellWidget(row, _COL_ATTR, attr_combo)

        # Mode combo
        mode_combo = QComboBox()
        mode_combo.blockSignals(True)
        mode_combo.addItems(_AGG_MODES)
        mode_combo.setCurrentText(mode)
        mode_combo.blockSignals(False)
        mode_combo.currentTextChanged.connect(
            lambda _text, w=mode_combo: self._with_row(w, _COL_MODE, self._on_row_mode_changed))
        self._table.setCellWidget(row, _COL_MODE, mode_combo)

        # Iteration combo — which loop iteration the bound applies to.
        iter_combo = QComboBox()
        iter_combo.setToolTip(_ITER_TOOLTIP)
        iter_combo.blockSignals(True)
        iter_combo.addItems(filter_iteration_labels(self._num_itr()))
        iter_combo.blockSignals(False)
        self._table.setCellWidget(row, _COL_ITER, iter_combo)
        self._set_row_iteration(row, itr, attr_combo.currentText())
        iter_combo.currentTextChanged.connect(
            lambda _text, w=iter_combo: self._with_row(w, _COL_ITER, self._on_row_selection_changed)
        )

        # Min / Max spinners — use debounce timer so dragging doesn't hammer the renderer
        min_spin = _make_spin(lo)
        max_spin = _make_spin(hi)
        min_spin.setProperty("inclusive", bool(min_inclusive))
        max_spin.setProperty("inclusive", bool(max_inclusive))
        min_spin.editingFinished.connect(self._apply_all)
        max_spin.editingFinished.connect(self._apply_all)
        self._table.setCellWidget(row, _COL_MIN, min_spin)
        self._table.setCellWidget(row, _COL_MAX, max_spin)
        # Brackets: whether Min / Max themselves pass; a click applies at once,
        # like the On box.
        self._table.setCellWidget(row, _COL_MIN_INC, _BoundBracket(min_spin, "min", self._apply_all))
        self._table.setCellWidget(row, _COL_MAX_INC, _BoundBracket(max_spin, "max", self._apply_all))

        # Eye / display-in-histogram button
        eye_btn = QPushButton("👁")
        eye_btn.setFixedWidth(30)
        eye_btn.setToolTip("Show this filter in the histogram")
        eye_btn.setAutoDefault(False)
        eye_btn.setDefault(False)
        eye_btn.clicked.connect(
            lambda _=False, w=eye_btn: self._with_row(w, _COL_DISPLAY, self._display_filter))
        self._table.setCellWidget(row, _COL_DISPLAY, eye_btn)

        # Delete button
        del_btn = QPushButton("✕")
        del_btn.setFixedWidth(30)
        del_btn.setAutoDefault(False)
        del_btn.setDefault(False)
        del_btn.clicked.connect(
            lambda _=False, w=del_btn: self._with_row(w, _COL_DELETE, self._delete_row))
        self._table.setCellWidget(row, _COL_DELETE, del_btn)

        self._enforce_trace_mode(row)
        if auto_range:
            self._auto_fill_range(attr_combo.currentText(), row)
        else:
            self._configure_row_spinners(row, keep_values=True)
        self._table.resizeColumnsToContents()

    def _on_row_attr_changed(self, attr: str, row: int) -> None:
        # The iteration selector is attribute-specific (cfr/efc default to their
        # measured iteration), so re-derive it for the new attribute.
        self._set_row_iteration(row, None, attr)
        self._enforce_trace_mode(row)
        self._auto_fill_range(attr, row)
        self._table.resizeColumnsToContents()

    def _on_row_mode_changed(self, row: int) -> None:
        self._enforce_trace_mode(row)
        self._configure_row_spinners(row, keep_values=True)

    def _enforce_trace_mode(self, row: int) -> None:
        attr_combo = self._table.cellWidget(row, _COL_ATTR)
        mode_combo = self._table.cellWidget(row, _COL_MODE)
        if not isinstance(attr_combo, QComboBox) or not isinstance(mode_combo, QComboBox):
            return
        trace_wise = is_trace_wise_attribute(attr_combo.currentText())
        mode_combo.blockSignals(True)
        if trace_wise:
            mode_combo.setCurrentText("trace mean")
            mode_combo.setEnabled(False)
            mode_combo.setToolTip("This is a track-level attribute expanded per localization; filtering uses trace mean.")
        else:
            mode_combo.setEnabled(True)
            mode_combo.setToolTip("")
        mode_combo.blockSignals(False)

    def _configure_row_spinners(self, row: int, *, keep_values: bool) -> None:
        ds = self._dataset()
        attr_combo = self._table.cellWidget(row, _COL_ATTR)
        mode_combo = self._table.cellWidget(row, _COL_MODE)
        min_spin = self._table.cellWidget(row, _COL_MIN)
        max_spin = self._table.cellWidget(row, _COL_MAX)
        if ds is None or not isinstance(attr_combo, QComboBox) or not isinstance(mode_combo, QComboBox):
            return
        if not isinstance(min_spin, SmartBoundsSpinBox) or not isinstance(max_spin, SmartBoundsSpinBox):
            return
        attr = attr_combo.currentText()
        if attr not in ds.attr:
            return
        raw_values, range_values = _filter_spinner_values(
            ds, attr, mode_combo.currentText(), itr=self._row_iteration(row),
        )
        if raw_values.size == 0 or range_values.size == 0:
            return
        vals_float = range_values.astype(float, copy=False)
        finite = vals_float[np.isfinite(vals_float)]
        if finite.size == 0:
            return
        data_min = float(np.nanmin(finite))
        data_max = float(np.nanmax(finite))
        mode = mode_combo.currentText()
        for spin, fallback in ((min_spin, data_min), (max_spin, data_max)):
            spin.blockSignals(True)
            spin.configure(
                value=float(spin.value()) if keep_values else fallback,
                values=raw_values,
                data_min=data_min,
                data_max=data_max,
                mode=mode,
            )
            spin.blockSignals(False)

    def _row_of(self, widget: QWidget, col: int) -> int | None:
        """The row whose *col* cell holds *widget* now (rows shift on delete)."""
        for row in range(self._table.rowCount()):
            if self._table.cellWidget(row, col) is widget:
                return row
        return None

    def _with_row(self, widget: QWidget, col: int, handler, *args) -> None:
        row = self._row_of(widget, col)
        if row is not None:
            handler(*args, row)

    def _delete_row(self, row: int) -> None:
        self._table.removeRow(row)
        self._apply_all()  # views update immediately when a row is removed

    def _auto_fill_range(self, attr: str, row: int | None = None) -> None:
        """Fill Min/Max spinners with the attribute's actual range."""
        ds = self._dataset()
        if ds is None or attr not in ds.attr:
            return
        if row is None:
            # Find the row that triggered this (by sender)
            for r in range(self._table.rowCount()):
                if self._table.cellWidget(r, _COL_ATTR) is self.sender():
                    row = r
                    break
        if row is None:
            return
        mode_combo = self._table.cellWidget(row, _COL_MODE)
        mode = mode_combo.currentText() if isinstance(mode_combo, QComboBox) else "per loc"
        raw_vals, range_vals = _filter_spinner_values(
            ds, attr, mode, itr=self._row_iteration(row),
        )
        finite = range_vals.astype(float, copy=False)
        finite = finite[np.isfinite(finite)]
        if finite.size == 0:
            return
        lo, hi = float(np.nanmin(finite)), float(np.nanmax(finite))

        # Bounds reset to the data's own extremes become inclusive: an
        # exclusive end left over from the previous attribute would drop them.
        for col, val in ((_COL_MIN, lo), (_COL_MAX, hi)):
            spin = self._table.cellWidget(row, col)
            if isinstance(spin, SmartBoundsSpinBox):
                spin.blockSignals(True)
                spin.configure(value=val, values=raw_vals, data_min=lo, data_max=hi, mode=mode)
                spin.setProperty("inclusive", True)
                spin.blockSignals(False)

    # ------------------------------------------------------------------
    # Apply / Reset
    # ------------------------------------------------------------------

    def _apply_all(self) -> None:
        ds = self._dataset()
        if ds is None:
            return

        mask = np.ones(ds.prop.num_loc, dtype=bool)
        specs: list[dict] = []

        for row in range(self._table.rowCount()):
            evaluated = self._row_filter(ds, row)
            if evaluated is None:
                continue
            spec, row_mask = evaluated
            specs.append(spec)
            if row_mask is not None:
                mask &= row_mask

        ds.state["filter_specs"] = specs

        self._applying = True
        ds.filter_mask = mask
        self._state.notify_filter_changed(self._dataset_idx)
        self._applying = False
        self._record_filter(ds, specs)

        n_pass = int(mask.sum())
        self._info.setText(
            f"{n_pass:,} / {ds.prop.num_loc:,} localisations pass all enabled filters."
        )

    def _row_filter(self, ds, row: int) -> tuple[dict, np.ndarray | None] | None:
        """``(spec, per-loc mask)`` of one switched-on row; ``None`` when it is
        off or incomplete. The mask is ``None`` when the attribute has no per-loc
        1-D representation (the spec still applies on the raw store in the plot
        windows)."""
        chk = self._table.cellWidget(row, _COL_ENABLED)
        if not (isinstance(chk, QCheckBox) and chk.isChecked()):
            return None

        attr_combo = self._table.cellWidget(row, _COL_ATTR)
        mode_combo = self._table.cellWidget(row, _COL_MODE)
        min_spin   = self._table.cellWidget(row, _COL_MIN)
        max_spin   = self._table.cellWidget(row, _COL_MAX)
        if any(widget is None for widget in (attr_combo, mode_combo, min_spin, max_spin)):
            return None

        attr = attr_combo.currentText()
        mode = mode_combo.currentText()
        lo   = min_spin.value()
        hi   = max_spin.value()
        lo_inc = _bound_inclusive(min_spin)
        hi_inc = _bound_inclusive(max_spin)

        if attr not in ds.attr:
            return None

        itr_sel = self._row_iteration(row)

        # Persist the spec so it can be re-evaluated against the raw
        # all-iteration store (Stage B iteration/validity browsing). "itr"
        # records the iteration the bound was authored against, so the
        # filter is reproducible across iteration browsing and JSON
        # round-trips.
        spec = {
            "attribute": attr, "mode": mode,
            "lo": float(lo), "hi": float(hi),
            "lo_inc": lo_inc, "hi_inc": hi_inc,
            "itr": itr_sel,
        }

        raw = attr_values_for_selection(ds, attr, itr=itr_sel)
        if raw is None:
            return spec, None
        raw = np.asarray(raw).ravel().astype(float)
        return spec, _compute_mask(raw, mode, lo, hi, ds, lo_inc, hi_inc)

    # ------------------------------------------------------------------
    # Auto: data-derived bounds from the Preferences ▸ Process rules
    # ------------------------------------------------------------------

    def _auto_rules(self) -> tuple[list[dict], list[str]]:
        """The switched-on rules, in order, and a reason per unusable rule."""
        from minflux_viewer.core import auto_filter as af

        stored = (((self._state.prefs or {}).get("process") or {}).get("filter") or {}).get(
            "auto_rules")
        rules, skipped = af.normalize_rules(af.default_auto_rules() if stored is None else stored)
        return [rule for rule in rules if rule["enabled"]], skipped

    def _refresh_auto_tooltip(self) -> None:
        from minflux_viewer.core import auto_filter as af

        rules, skipped = self._auto_rules()
        lines = [af.describe_rule(rule) for rule in rules] or ["(no rule is switched on)"]
        self._auto_btn.setToolTip(
            "Add or update one filter row per rule, with bounds computed from the data.\n"
            "Rules run top to bottom, each on the localizations passing the filters\n"
            "already on and the rules above it:\n  "
            + "\n  ".join(lines + skipped)
            + "\nEdit the rules in Preferences ▸ Process ▸ Filter.")

    def _target_row(self, attr: str, used: set[int]) -> int | None:
        """The row an Auto rule for *attr* updates: the one Auto made earlier,
        else the first row on that attribute -- so one attribute keeps one row
        rather than gaining a second that would AND with the first."""
        candidates = []
        for row in range(self._table.rowCount()):
            combo = self._table.cellWidget(row, _COL_ATTR)
            if isinstance(combo, QComboBox) and combo.currentText() == attr and row not in used:
                candidates.append((not bool(combo.property("auto_rule")), row))
        return min(candidates)[1] if candidates else None

    def _gated_values(self, ds, raw: np.ndarray, mode: str, gate: np.ndarray) -> np.ndarray:
        """The values a rule sees: per localization, or one per trace that still
        has a localization passing *gate*."""
        if mode == "per loc":
            return raw[gate]
        fn = trace_agg_func(mode)
        trace_idx = np.asarray(getattr(ds.prop, "trace_idx", np.empty((0, 2))), dtype=int)
        n_traces = int(getattr(ds.prop, "num_traces", 0) or trace_idx.shape[0])
        values: list[float] = []
        with np.errstate(all="ignore"):
            for start, stop in trace_idx[:n_traces]:
                s, e = max(0, int(start)), min(int(stop), raw.size - 1) + 1
                if e > s and gate[s:e].any():
                    values.append(float(fn(raw[s:e])))
        return np.asarray(values, dtype=float)

    def _apply_auto_rules(self) -> None:
        """*Auto*: one filter row per Preferences ▸ Process ▸ Filter rule.

        Each rule is evaluated, in order, on the localizations that pass the
        rows already switched on (other than those Auto is about to update) and
        the rules before it; its bounds are entered as an ordinary row, which
        the user can then edit. The row stands on its own: its bounds are kept
        within the whole dataset's range for the attribute (the range the row's
        Min/Max cover), not the range of the localizations the rule saw, so it
        bounds only what the rule found whatever the other rows do. A rule that
        finds nothing to suggest leaves the table as it was and is reported, as
        is every bound that was set.
        """
        from minflux_viewer.core import auto_filter as af

        ds = self._dataset()
        if ds is None:
            return
        self._refresh_auto_tooltip()
        rules, notes = self._auto_rules()
        if not rules:
            self._info.setText("Auto: no rule is switched on "
                               "(Preferences ▸ Process ▸ Filter).")
            return

        targets: dict[int, int | None] = {}
        used: set[int] = set()
        for position, rule in enumerate(rules):
            row = self._target_row(rule["attribute"], used)
            targets[position] = row
            if row is not None:
                used.add(row)
        gate = np.ones(ds.prop.num_loc, dtype=bool)
        for row in range(self._table.rowCount()):
            if row in used:
                continue
            evaluated = self._row_filter(ds, row)
            if evaluated is not None and evaluated[1] is not None:
                gate &= evaluated[1]

        applied: list[str] = []
        for position, rule in enumerate(rules):
            attr = rule["attribute"]
            if attr not in ds.attr or attr not in self._numeric_attrs:
                notes.append(f"{attr}: not an attribute of this dataset")
                continue
            row = targets[position]
            created = row is None
            if row is None:
                mode = "trace mean" if is_trace_wise_attribute(attr) else "per loc"
                self._add_row(attr=attr, mode=mode, enabled=False, auto_range=True)
                row = self._table.rowCount() - 1
            mode_combo = self._table.cellWidget(row, _COL_MODE)
            mode = mode_combo.currentText() if isinstance(mode_combo, QComboBox) else "per loc"
            itr_sel = self._row_iteration(row)
            raw = attr_values_for_selection(ds, attr, itr=itr_sel)
            if raw is None:
                notes.append(f"{attr}: no per-localization values")
                if created:
                    self._table.removeRow(row)
                continue
            raw = np.asarray(raw).ravel().astype(float)
            _raw, range_values = _filter_spinner_values(ds, attr, mode, itr=itr_sel)
            finite = range_values.astype(float, copy=False)
            finite = finite[np.isfinite(finite)]
            if finite.size == 0:
                notes.append(f"{attr}: no finite values")
                if created:
                    self._table.removeRow(row)
                continue
            data_lo, data_hi = float(finite.min()), float(finite.max())
            bound = af.suggest_bounds(self._gated_values(ds, raw, mode, gate), rule,
                                      data_range=(data_lo, data_hi))
            if not bound.ok:
                notes.append(f"{attr}: {bound.note}")
                if created:
                    self._table.removeRow(row)
                continue

            lo = data_lo if bound.lo is None else float(bound.lo)
            hi = data_hi if bound.hi is None else float(bound.hi)
            self._set_row_bounds(row, lo, hi, data_lo, data_hi, raw, mode)
            attr_combo = self._table.cellWidget(row, _COL_ATTR)
            if attr_combo is not None:
                attr_combo.setProperty("auto_rule", True)
            gate &= _compute_mask(raw, mode, lo, hi, ds)
            applied.append(f"{attr} {_bounds_text(bound, lo, hi)} ({bound.note})")

        self._table.resizeColumnsToContents()
        self._apply_all()
        n_pass = int(np.asarray(ds.filter_mask, dtype=bool).sum())
        if applied:
            line = (f"Auto filter on '{ds.name}': " + "; ".join(applied)
                    + f". Rules evaluated in order, each on the localizations passing "
                      f"the filters before it; {n_pass:,} of {ds.prop.num_loc:,} "
                      f"localizations pass.")
            self._state.log(line, "INFO")
        report = "Auto: " + ("; ".join(applied) if applied else "no bound was set")
        if notes:
            report += "  |  " + "; ".join(notes)
        self._info.setText(report)
        self._info.setToolTip(report)
        self._info.setWordWrap(True)

    def _set_row_bounds(self, row: int, lo: float, hi: float, data_lo: float,
                        data_hi: float, raw: np.ndarray, mode: str) -> None:
        """Write *lo*/*hi* into a row and tick it, without triggering an apply."""
        for col, value in ((_COL_MIN, lo), (_COL_MAX, hi)):
            spin = self._table.cellWidget(row, col)
            if isinstance(spin, SmartBoundsSpinBox):
                spin.blockSignals(True)
                spin.configure(value=value, values=raw, data_min=min(data_lo, lo),
                               data_max=max(data_hi, hi), mode=mode)
                spin.setProperty("inclusive", True)
                spin.blockSignals(False)
        chk = self._table.cellWidget(row, _COL_ENABLED)
        if isinstance(chk, QCheckBox):
            blocked = chk.blockSignals(True)
            try:
                chk.setChecked(True)
            finally:
                chk.blockSignals(blocked)

    def _record_filter(self, ds, specs: list[dict]) -> None:
        """Write the applied filter into a macro recording, as runnable code.

        GUI_RESULT: the bounds were chosen by eye against a histogram, but the
        outcome is ordinary data, so the recorded call replays without a user.

        ``supersedes_previous`` collapses a run of these into the last one --
        every checkbox toggle and bound edit re-applies, and a macro wants the
        filter the user settled on, not each intermediate drag.
        """
        recorder = getattr(self._state, "recorder", None)
        if recorder is None or not recorder.enabled:
            return
        try:
            code = f"mfv.data.set_filter({specs!r})"
        except Exception:
            return
        recorder.append(
            f"Filtered '{ds.name}'" if specs else f"Cleared the filter on '{ds.name}'",
            code=code,
            gui_class="gui_result",
            command="actionFilter",
            category="filter",
            supersedes_previous=True,
        )

    def _update_info(self) -> None:
        """Refresh the pass-count line without re-applying the filters."""
        ds = self._dataset()
        if ds is None:
            self._info.setText("")
            return
        n_pass = int(np.asarray(ds.filter_mask, dtype=bool).sum())
        self._info.setText(
            f"{n_pass:,} / {ds.prop.num_loc:,} localisations pass all enabled filters."
        )

    def _set_all_rows_enabled(self, enabled: bool) -> None:
        """Tick or untick every filter row, then apply once.

        This backs both **All filters On** and **All filters Off**, which act on
        the rows -- the table's ``On`` boxes and the linked views always agree
        afterwards. The button they replaced ("Reset all filters") cleared
        ``filter_specs`` and the mask *directly* and left every ``On`` box
        ticked, so the dialog claimed filters were active while the data was
        ungated, and the next edit to any row silently brought them all back.

        Off keeps the rows (unticked), so a filter can be switched back on
        individually; ``_apply_all`` skips unticked rows, so the end state is
        the same all-True mask and empty ``filter_specs`` the old reset wrote.

        Each row's checkbox is wired to ``_apply_all``, so the boxes are set
        with their signals blocked and the single apply is done here -- eight
        rows would otherwise re-filter and redraw every linked view eight times.
        """
        for row in range(self._table.rowCount()):
            chk = self._table.cellWidget(row, _COL_ENABLED)
            if not isinstance(chk, QCheckBox) or chk.isChecked() == enabled:
                continue
            blocked = chk.blockSignals(True)
            try:
                chk.setChecked(enabled)
            finally:
                chk.blockSignals(blocked)
        self._apply_all()

    def _display_filter(self, row: int) -> None:
        ds = self._dataset()
        if ds is None or not (0 <= row < self._table.rowCount()):
            return
        attr_combo = self._table.cellWidget(row, _COL_ATTR)
        mode_combo = self._table.cellWidget(row, _COL_MODE)
        min_spin = self._table.cellWidget(row, _COL_MIN)
        max_spin = self._table.cellWidget(row, _COL_MAX)
        if not all(isinstance(w, (QComboBox, SmartBoundsSpinBox)) for w in (attr_combo, mode_combo, min_spin, max_spin)):
            return
        if self._dataset_idx is not None:
            self._state.set_active(self._dataset_idx)
        main = self._main_window()
        hist = None
        histogram_existed = False
        if main is not None:
            existing_hist = getattr(main, "_histogram_windows", {}).get(self._dataset_idx)
            histogram_existed = existing_hist is not None and existing_hist.isVisible()
            hist = main._show_histogram(self._dataset_idx)
        if hist is None:
            from minflux_viewer.ui.plots.histogram_window import HistogramWindow
            hist = HistogramWindow(self._state, dataset_idx=self._dataset_idx)
            hist.show()
        hist.show()
        hist.raise_()
        hist.activateWindow()

        enabled_chk = self._table.cellWidget(row, _COL_ENABLED)
        snapshot = {
            "enabled": enabled_chk.isChecked() if isinstance(enabled_chk, QCheckBox) else False,
            "attr": attr_combo.currentText(),
            "mode": mode_combo.currentText(),
            "lo": float(min_spin.value()),
            "hi": float(max_spin.value()),
            "lo_inc": _bound_inclusive(min_spin),
            "hi_inc": _bound_inclusive(max_spin),
            "mask": ds.filter_mask.copy(),
        }

        def write_values(
            lo: float,
            hi: float,
            _lo_inc: bool = True,
            _hi_inc: bool = True,
            histogram_state: dict | None = None,
        ) -> None:
            # Update the row from the live histogram controls before applying
            # the bounds.  The histogram edit session is allowed to change
            # attribute, aggregation, and iteration while it remains open.
            if isinstance(histogram_state, dict):
                hist_attr = str(histogram_state.get("attribute", ""))
                hist_mode = str(histogram_state.get("aggregation", ""))
                if hist_attr in self._numeric_attrs:
                    attr_combo.blockSignals(True)
                    attr_combo.setCurrentText(hist_attr)
                    attr_combo.blockSignals(False)
                if mode_combo.findText(hist_mode) >= 0:
                    mode_combo.blockSignals(True)
                    mode_combo.setCurrentText(hist_mode)
                    mode_combo.blockSignals(False)
                self._enforce_trace_mode(row)
                self._set_row_iteration(
                    row,
                    histogram_state.get("itr"),
                    attr_combo.currentText(),
                )
            min_spin.setValue(min(lo, hi))
            max_spin.setValue(max(lo, hi))
            min_spin.setProperty("inclusive", bool(_lo_inc))
            max_spin.setProperty("inclusive", bool(_hi_inc))
            self._table.resizeColumnsToContents()
            chk = self._table.cellWidget(row, _COL_ENABLED)
            if isinstance(chk, QCheckBox):
                chk.setChecked(True)
            self._apply_all()

        def cancel() -> None:
            attr_combo.setCurrentText(snapshot["attr"])
            mode_combo.setCurrentText(snapshot["mode"])
            min_spin.setValue(snapshot["lo"])
            max_spin.setValue(snapshot["hi"])
            min_spin.setProperty("inclusive", snapshot["lo_inc"])
            max_spin.setProperty("inclusive", snapshot["hi_inc"])
            if isinstance(enabled_chk, QCheckBox):
                enabled_chk.setChecked(snapshot["enabled"])
            ds.filter_mask = snapshot["mask"]
            self._state.notify_filter_changed(self._dataset_idx)
            self._update_info()

        # The histogram must plot exactly the values this row filters on, so the
        # row's Iter setting travels with the edit request.
        hist.start_filter_edit(
            attr=attr_combo.currentText(),
            mode=mode_combo.currentText(),
            lo=min_spin.value(),
            hi=max_spin.value(),
            itr=self._row_iteration(row),
            on_update=write_values,
            on_finish=write_values,
            on_cancel=cancel,
            restore_view_on_finish=histogram_existed,
            restore_view_on_cancel=histogram_existed,
            # The edit hands these back on Update/Finish; without them it
            # started inclusive and turned an exclusive row inclusive.
            inclusive_min=snapshot["lo_inc"],
            inclusive_max=snapshot["hi_inc"],
        )

    def _main_window(self):
        from PyQt6.QtWidgets import QApplication, QMainWindow
        for widget in QApplication.topLevelWidgets():
            if isinstance(widget, QMainWindow) and hasattr(widget, "_show_histogram"):
                return widget
        return None

    # ------------------------------------------------------------------
    # JSON save / load
    # ------------------------------------------------------------------

    def _save_json(self) -> None:
        default_dir = self._state.prefs["file"].get("default_folder", str(Path.home()))
        path, _ = QFileDialog.getSaveFileName(
            self, "Save filter", default_dir, "Filter JSON (*.json)"
        )
        if not path:
            return

        rows = []
        for row in range(self._table.rowCount()):
            chk  = self._table.cellWidget(row, _COL_ENABLED)
            attr = self._table.cellWidget(row, _COL_ATTR)
            mode = self._table.cellWidget(row, _COL_MODE)
            lo   = self._table.cellWidget(row, _COL_MIN)
            hi   = self._table.cellWidget(row, _COL_MAX)
            attr_name = attr.currentText() if isinstance(attr, QComboBox) else ""
            rows.append({
                "apply":     isinstance(chk, QCheckBox) and chk.isChecked(),
                "attribute": attr_name,
                "value_as":  mode.currentText() if isinstance(mode, QComboBox) else "per loc",
                "min":       lo.value() if isinstance(lo, QDoubleSpinBox) else 0.0,
                "max":       hi.value() if isinstance(hi, QDoubleSpinBox) else 1.0,
                "min_inclusive": _bound_inclusive(lo) if isinstance(lo, QDoubleSpinBox) else True,
                "max_inclusive": _bound_inclusive(hi) if isinstance(hi, QDoubleSpinBox) else True,
                # Iteration the bound is authored against. NB: NOT "itr" — that
                # key collides with the raw MINFLUX data-column name and would
                # make filter_io misclassify the file as data (see filter_io.py).
                "iteration": self._row_iteration(row),
            })
        try:
            save_filter_json_file(path, rows)
        except Exception as exc:
            QMessageBox.critical(self, "Save error", str(exc))
            return
        self._info.setText(f"Saved: {Path(path).name}")

    def load_filter_json(self, path: str | None = None) -> None:
        """Load a JSON filter file and APPEND its rows to the table.

        If *path* is None a file-open dialog is shown.  Existing rows are
        kept; new rows are added at the bottom.
        """
        if path is None:
            default_dir = self._state.prefs["file"].get("default_folder", str(Path.home()))
            path, _ = QFileDialog.getOpenFileName(
                self, "Load filter", default_dir, "Filter JSON (*.json)"
            )
        if not path:
            return
        try:
            # Validates the field values too, so a bad one is named here
            # rather than guessed at (bool("false") is True).
            rows = load_filter_json_file(path)
        except Exception as exc:
            QMessageBox.critical(self, "Load error", str(exc))
            return
        self.append_filter_rows(rows, source=Path(path).name)

    def append_filter_rows(self, rows, *, source: str = "") -> int:
        """Append preset rows already read and checked by
        ``core.filter_io.load_filter_json``; returns how many were added.

        A file opened from the main window is read there once, and its rows
        handed here, so a bad preset is reported by that open -- not read a
        second time with its own error dialog.
        """
        added = 0
        for r in rows:
            self._add_row(
                attr    = r.get("attribute", ""),
                mode    = r.get("value_as", "per loc"),
                lo      = float(r.get("min", 0.0)),
                hi      = float(r.get("max", 1.0)),
                enabled = bool(r.get("apply", False)),
                min_inclusive = inclusive_flag(r, "min_inclusive"),
                max_inclusive = inclusive_flag(r, "max_inclusive"),
                auto_range = False,
                # Absent in a filter file saved before the column existed:
                # iteration -> the attribute's default (effective for cfr/efc,
                # else last).
                itr      = r.get("iteration", None),
            )
            added += 1
        self._info.setText(f"Appended {added} row(s)" + (f" from {source}" if source else ""))
        return added

    # ------------------------------------------------------------------
    # Drag-and-drop  (JSON filter files)
    # ------------------------------------------------------------------

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                path = url.toLocalFile()
                if path.lower().endswith(".json") and is_filter_json_file(path):
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dragMoveEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                path = url.toLocalFile()
                if path.lower().endswith(".json") and is_filter_json_file(path):
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        for url in event.mimeData().urls():
            path = url.toLocalFile()
            if path.lower().endswith(".json"):
                self.load_filter_json(path)
        event.acceptProposedAction()

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    def _on_active_changed(self, _idx) -> None:
        _idx = event_index(self._state, _idx)
        if _idx is None:
            return
        if self._dataset_idx is None and _idx is not None:
            self._dataset_idx = _idx
        self._populate_attr_lists()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _bounds_text(bound, lo: float, hi: float) -> str:
    """``≤ hi`` / ``≥ lo`` for a one-sided rule, ``∈ [lo, hi]`` for both sides.

    Auto always writes inclusive bounds (``_set_row_bounds``), hence ``≤``,
    ``≥`` and the closed brackets.
    """
    from minflux_viewer.core.auto_filter import format_value

    if bound.lo is None:
        return f"≤ {format_value(hi)}"
    if bound.hi is None:
        return f"≥ {format_value(lo)}"
    return "∈ " + _interval_text(lo, hi, lo_inc=True, hi_inc=True)


def _interval_text(lo: float, hi: float, *, lo_inc: bool, hi_inc: bool) -> str:
    """``[lo, hi]`` with ``(`` / ``)`` on an exclusive end.

    The numbers carry no thousands separators: inside an interval a grouping
    comma would read as the comma between the two ends.
    """
    from minflux_viewer.core.auto_filter import format_value

    def number(value: float) -> str:
        return format_value(value).replace(",", "")

    return (("[" if lo_inc else "(") + f"{number(lo)}, {number(hi)}"
            + ("]" if hi_inc else ")"))


def _make_spin(value: float) -> SmartBoundsSpinBox:
    spin = SmartBoundsSpinBox()
    spin.configure(value=value, data_min=value, data_max=value, mode="per loc")
    return spin


def _prioritize_filter_attrs(attrs: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for name in _FILTER_ATTR_PRIORITY:
        if name in attrs and name not in seen:
            ordered.append(name)
            seen.add(name)
    for name in attrs:
        if name not in seen:
            ordered.append(name)
            seen.add(name)
    return ordered


def _filter_spinner_values(
    ds,
    attr: str,
    mode: str,
    *,
    itr: str | int | None = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """``(per-loc values, values the Min/Max range is derived from)``.

    ``itr`` selects which value space the bounds live in, so the spinners
    auto-range over the same numbers the filter actually tests.
    """
    raw = attr_values_for_selection(ds, attr, itr=itr)
    raw = np.empty(0) if raw is None else np.asarray(raw).ravel()
    if raw.size == 0 or mode == "per loc":
        return raw, raw
    raw_float = raw.astype(float, copy=False)
    trace_idx = np.asarray(getattr(ds.prop, "trace_idx", np.empty((0, 2))), dtype=int)
    num_traces = int(getattr(ds.prop, "num_traces", 0) or trace_idx.shape[0])
    if trace_idx.ndim != 2 or trace_idx.shape[1] < 2 or num_traces <= 0:
        return raw, raw
    fn = trace_agg_func(mode)
    values: list[float] = []
    with np.errstate(all="ignore"):
        for start, stop in trace_idx[:num_traces]:
            start_i = max(0, int(start))
            stop_i = min(int(stop), raw_float.size - 1)
            if stop_i < start_i:
                continue
            values.append(float(fn(raw_float[start_i:stop_i + 1])))
    return raw, np.asarray(values, dtype=float)


def _compute_mask(
    raw: np.ndarray,
    mode: str,
    lo: float,
    hi: float,
    ds,
    lo_inclusive: bool = True,
    hi_inclusive: bool = True,
) -> np.ndarray:
    """Return a per-loc boolean mask for a single filter row."""
    from minflux_viewer.utils.filters import compute_filter_mask
    return compute_filter_mask(
        raw, mode, lo, hi,
        ds.prop.trace_idx,
        ds.prop.num_loc_per_trace,
        ds.prop.num_traces,
        lo_inclusive,
        hi_inclusive,
    )
