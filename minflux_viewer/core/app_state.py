"""
minflux_viewer.core.app_state
==============================
Central application state — the Python/Qt equivalent of the MATLAB ``app``
object.

Holds
-----
* The list of loaded datasets (``datasets``), each with a stable key
  (``entries``; see :mod:`minflux_viewer.core.dataset_key`)
* The active dataset, tracked by key (``active_key``); ``active_idx`` is its
  position, derived from the key
* Application preferences    (``prefs``)

Emits Qt signals when state changes so every UI component can react without
being directly coupled to any other component.
"""

from __future__ import annotations

import copy
import itertools
import json
import logging
import os
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from PyQt6.QtCore import QObject, QSettings, pyqtBoundSignal, pyqtSignal

from ..colors import (
    DEFAULT_COLOR_PREFS,
    changed_color_paths,
    configure_colors,
    normalize_color_preferences,
    normalize_rgba,
)
from . import formats as _formats
from .auto_filter import default_auto_rules
from .coordinates import DEFAULT_CACHE_PERCENT, CoordinateService, cache_budget_bytes
from .dataset import MinfluxDataset
from .dataset_events import (
    ActiveDatasetChanged,
    ChangeAspect,
    DatasetAdded,
    DatasetChanged,
    DatasetRemoved,
    ManualAlignmentRequested,
)
from .dataset_key import DatasetEntry, DatasetKey
from .job_resources import DEFAULT_JOB_LIMIT, DEFAULT_MEMORY_PERCENT, configure_job_resources

if TYPE_CHECKING:
    pass


def format_progress_bar(fraction: float, *, width: int = 10, done: bool = False) -> str:
    """Render an ASCII progress bar like ``==========  42 % ==========``."""
    bar = "=" * width
    if done:
        return f"{bar}  DONE  {bar}"
    pct = int(round(max(0.0, min(1.0, fraction)) * 100.0))
    return f"{bar}  {pct:3d} % {bar}"


class _TaskProgress:
    """Handle yielded by :meth:`AppState.task` — call ``update(fraction)``."""

    def __init__(self, state: AppState, header: str = "") -> None:
        self._state = state
        self._header = header
        self._last_pct = -1

    def update(self, fraction: float) -> None:
        pct = int(round(max(0.0, min(1.0, fraction)) * 100.0))
        if pct != self._last_pct:                  # throttle: only on % change
            self._last_pct = pct
            self._state.log_progress(format_progress_bar(fraction))
            if self._header:                       # mirror into the status bar
                self._state.status_progress(self._header, fraction)


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

#: How many recent files are remembered on disk (the menu shows only
#: ``num_file_history`` of these). ~0.1-0.27 MB of paths — negligible.
MAX_RECENT_REMEMBERED: int = 1000

DEFAULT_PREFS: dict = {
    "file": {
        "num_file_history": 5,
        "keep_last_folder": True,
        "default_folder": str(Path.home()),
        "msr_open_mode": "reader",  # vendor files; saved application files restore directly
        "recent_files": [],
        "confirm_overwrite": True,
        "close_paraview_on_exit": True,
        "check_updates_on_startup": False,   # opt-in: no startup network call by default
        "paraview_path": "",
        "temp_folder": "",           # app-wide temp dir; empty = use system temp
    },
    "data": {
        "coordinate_cache_percent": DEFAULT_CACHE_PERCENT,
        "operation_memory_percent": DEFAULT_MEMORY_PERCENT,
        "background_job_limit": DEFAULT_JOB_LIMIT,
        # Optional empirical Z scaling; estimation and a fixed factor are both
        # explicit opt-ins in Preferences.
        "estimate_z_scaling_factor": False,
        "compute_loc_prec": True,
        "loc_precision_method": "stddev",  # "stddev" | "crlb" | "frc"
        "compute_local_density": True,
        "local_density_radius": 100,
        # 2D/3D threshold: datasets whose Z range is below this many nm
        # are treated as 2D (Z values forced to zero).
        "enforce_min_z_range": True,
        "min_z_range_nm": 5.0,
        # auto-open windows on load:
        "show_data_info": True,
        "show_dataset_manager": False,
        "show_attr_plot": False,
        "show_scatter": False,
        "show_histogram": False,
        "show_render": True,
        # When saving/exporting a data file (defaults that shrink the Save dialog):
        # Offered in the save dialog, from the one format registry. ``msr`` is
        # opt-in there: the writer is reverse-engineered, so it is available
        # but not ticked by default.
        "export_formats": _formats.default_save_formats(),
        "export_content": ["raw", "snapshot"],   # raw canonical / processed snapshot
        "export_include_attrs": True,            # original properties & attributes
        "export_include_derived": False,         # freeze derived attributes (snapshot)
        "export_include_recipe": True,           # write the metadata sidecar
        "export_filter_mode": "flag",            # "apply" (drop rows) | "flag" (ftr col)
    },
    "process": {
        # Preferences ▸ Process ▸ Filter: the rules the Filter dialog's *Auto*
        # button applies, in order (core/auto_filter.py). A list is a value, so a
        # saved list replaces this one whole.
        "filter": {
            "auto_rules": default_auto_rules(),
        },
    },
    "tracking": {
        # ``tim`` is canonical seconds.  Keep a user-facing value + unit so a
        # precision such as 1 µs is legible and can be changed without storing
        # a fragile, very small decimal in the UI itself.
        "timestamp_precision_value": 1.0,
        "timestamp_precision_unit": "us",
        # Analysis results are attached only when explicitly enabled. The
        # selected names still define the repeatable default for the workbench.
        "materialize_analysis_attributes": False,
        "analysis_attributes": [
            "msd_d", "msd_alpha", "msd_sigma_apparent", "step_angle",
            "track_straightness",
        ],
        # Tracking View presentation/playback defaults.
        "default_axis_mode": "trace",
        "default_projection": "XY",
        "tail_fraction": 0.04,
        "tail_grow": False,
        "tail_color_mode": "Channel",
        "tail_bands": 6,
        "tail_width": 2.0,
        "tail_head_opacity": 255,
        "tail_tip_opacity": 70,
        "head_symbol": "star",
        "head_size": 7,
        "backdrop_mode": "Render",
        "backdrop_level": "Normal",
        "playback_rate_hz": 10.0,
        "playback_loop": True,
        "role_displacement_nm": 25.0,
        "role_min_median_locs": 5,
    },
    "plot": {
        "z_scaling_factor": 0.67,
        "use_fixed_z_scaling_factor": False,
        "render_pixel_size": 2,
        "render_cmap": "hot",
        "render_xy_origin": "top_left",     # "top_left" | "bottom_left"
        "render_method": "basic",            # smoothed histogram
        "scatter_color_by": "tid",
        "scatter_cmap": "jet",
        "scatter_xy_origin": "top_left",    # "top_left" | "bottom_left"
        # Attribute Plot: draw a uniform subsample when the view holds more
        # points than the display budget (ui/plots/attribute_window.py). Off draws
        # every point, which costs ~19 s per redraw at 20 M raw rows.
        # Application-owned named gradients created from the LUT dialog.
        # Values are JSON-compatible ``{"stops": [[position, RGBA], ...]}``.
        "custom_colormaps": {},
        # User order of the colormap list (see the LUT dialog's Custom ▸
        # Reorder colormap list…). Empty = the order they are declared in.
        "colormap_order": [],
        "colormap_fold_solids": True,
        "roi_highlight_in_roi": True,   # highlight in-ROI data on the drawing view
        "roi_sync_highlight": True,     # highlight in-ROI data on other views too
        "roi_edge_size": 1,
        "roi_edit_widget_size": 8,
        "filter_bounds_size": 1,
        # Histogram Plot: which trace read-outs appear in the "As" dropdown...
        "histogram_values": ["trace mean", "trace median"],
        # ...and which pooled modes appear in its "Iter" dropdown (see
        # core.iteration.POOL_KEYS). All four by default.
        "histogram_iterations": ["flatten", "stacked", "sum", "average"],
        # Last-used manual overlay-alignment controls. Translation is physical nm.
        "render_alignment_translation_nm": 1.0,
        "render_alignment_rotation_deg": 0.1,
        "scatter_alignment_translation_nm": 1.0,
        "scatter_alignment_rotation_deg": 0.1,
        "confocal_alignment_translation_px": 0.5,
        "confocal_alignment_rotation_deg": 0.1,
    },
    "colors": copy.deepcopy(DEFAULT_COLOR_PREFS),
    "plugin": {
        "msr_export_folder": "",
        "msr_last_open_folder": "",
        "msr_remember_last": True,
        "msr_omit_long_file_names": True,
        "msr_file_name_omit_position": "end",
        # -- extension layer -------------------------------------------------
        # These keys are declared together, by the extension-layer foundation
        # phase, so the plugin-discovery and external-library work can proceed
        # in parallel without both editing this file. Each is consumed by
        # exactly one module.
        #
        # Plugin discovery (plugins/loader.py):
        "paths": [],              # extra plugin roots, beyond the app and per-user dirs
        "scan_user_dir": True,    # scan %APPDATA%/… (macOS: Application Support)
        "confirmed_dirs": [],     # roots the user has accepted; a new root is confirmed once
        # External Python libraries (core/user_libs.py):
        "user_lib_paths": [],     # extra site-packages roots APPENDED to sys.path
        "user_lib_enabled": True,
        "installed_packages": {}, # manifest of pip --target installs: {name: version}
    },
    "shortcuts": {
        "focus_main_window": "Shift+V",
        "close_window": "W",
        "show_info": "Ctrl+I",
        "duplicate": "Shift+D",
        "filter": "Shift+F",
        "next_window": "Tab",
        "previous_window": "Shift+Tab",
        "next_dataset": "Ctrl+Tab",
        "previous_dataset": "Ctrl+Shift+Tab",
        "open": "Ctrl+O",
        "open_msr": "",
        "save": "Ctrl+S",
        "render": "Ctrl+R",
        "tracking_view": "Ctrl+T",
        "brightness_contrast": "Shift+C",
        "attribute_plot": "Ctrl+1",
        "attribute_histogram": "Ctrl+2",
        "scatter_plot": "Ctrl+3",
        "log": "Ctrl+L",
        "console": "Ctrl+Shift+L",
        "preferences": "Shift+P",
        "dataset_manager": "Ctrl+D",
    },
    "attributes": {
        "enabled": [
            "vld", "itr", "tid", "loc", "efo", "cfr", "dcr", "tim", "sta",
        ],
        "computed": [
            "idx", "siz", "dst", "dur", "len", "spd", "dt", "tim_trace", "den",
        ],
    },
    "mbm_handling": {
        "only_used_for_drift_correction": False,
        "minimum_localizations_per_bead": 10,
        "average_method": "median",
        "average_occurrence_count": 10,
        "transform_type": "rigid XY + translational Z",
        "align_to_channel": "first",
    },
    # Magic-wand tolerances. The value band is a PERCENTAGE of the attribute's
    # finite range, because the attributes differ by orders of magnitude -- one
    # absolute slider cannot serve cfr (0..1) and tid (thousands) alike.
    "wand": {
        "distance_nm": 20.0,
        "value_percent": 10.0,
    },
    "measurements": {
        "area": True,
        "mean": True,
        "standard_deviation": False,
        "modal": False,
        "min_max": False,
        "centroid": False,
        "center_of_mass": False,
        "perimeter": False,
        "bounding_rectangle": False,
        "fit_ellipse": False,
        "shape_descriptors": False,
        "feret": False,
        "integrated_density": False,
        "median": False,
        "skewness": False,
        "kurtosis": False,
        "area_fraction": False,
        "stack_position": False,
        "limit_to_threshold": False,
        "display_label": False,
        "invert_y": False,
        "scientific_notation": False,
        "add_to_overlay": False,
        "nan_empty_cells": False,
        "redirect_to": "None",
        "decimal_places": 3,
    },
}


def _merge(saved: dict, defaults: dict, _path: tuple[str, ...] = ()) -> dict:
    """Recursively fill missing keys from *defaults* into *saved*.

    *defaults* is deep-copied: a plain ``dict()`` is shallow, so every key the
    user has not saved would hand back the **live** ``DEFAULT_PREFS`` sub-dict /
    list, and editing preferences would then mutate the module-level defaults
    for the rest of the process.
    """
    result = copy.deepcopy(defaults)
    for k, v in saved.items():
        path = (*_path, str(k))
        if path == ("colors", "solid") and isinstance(v, dict):
            # The ordered solid mapping is a user-managed collection. Missing
            # keys mean deleted colors, not old settings needing new defaults.
            result[k] = copy.deepcopy(v)
        elif k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _merge(v, result[k], path)
        else:
            result[k] = v
    return result


#: Every one-shot ``prefs["_migrations"]`` key, in application order.
#:
#: A **fresh** preference set starts with all of them recorded as applied (see
#: :func:`default_prefs`). A migration exists to rewrite *saved* preferences that
#: predate a layout change; ``DEFAULT_PREFS`` already **is** the current layout, so
#: running one against it can only contradict it. That is not hypothetical: the
#: fresh-install path is ``_migrate_prefs(deepcopy(DEFAULT_PREFS))``, and a fresh
#: dict carries no ``_migrations`` key, so every block below used to fire at once
#: and overwrite the declared defaults — ``v036`` forced
#: ``use_fixed_z_scaling_factor`` back to ``True`` no matter what
#: ``DEFAULT_PREFS`` said, and ``v021`` sets ``estimate_z_scaling_factor`` to
#: ``True`` against a ``False`` default (saved only by ``v036`` running after it).
#: Changing a default in ``DEFAULT_PREFS`` must be enough on its own.
_MIGRATION_KEYS: tuple[str, ...] = (
    "v021_compute_show_defaults",
    "v035_update_check_optin",
    "v036_fixed_z_scaling_factor_default",
    "v037_metric_overlay_alignment_steps",
    "v041_global_rgba_colours",
    "v042_linear_iteration_colours",
    "v043_msr_export_opt_in",
    "v044_rainbow_iteration_colours",
    "v045_jet_iteration_colours",
    "v046_drop_surplus_iteration_stops",
    "v047_extension_layer_defaults",
)


# Subtrees whose *shape* carries meaning, so a leaf-by-leaf merge would corrupt
# them. ``colors.solid`` is an ordered mapping whose key order drives every
# solid-colour menu and whose missing keys are deliberate deletions (see the
# global colour system rules), so a reordering or a deletion that changes no
# single value must still be applied. These are replaced wholesale, but only
# when the editor actually changed them.
_ATOMIC_PREF_SUBTREES: tuple[tuple[str, ...], ...] = (
    ("colors",),
)


def merge_pref_changes(live: dict, baseline: dict, edited: dict) -> list[str]:
    """Apply only what changed between *baseline* and *edited* onto *live*.

    A preferences editor takes a snapshot when it opens and hands it back when
    the user accepts. Assigning that snapshot wholesale silently reverts every
    write another part of the application made in between — recent files, custom
    colormaps, the colour registry, per-dialog settings. That is invisible to
    the user and unrecoverable, and it is the reason the Preferences dialog had
    to be modal.

    Writing only the changed leaves makes the editor safe to leave open: fields
    the user did not touch keep whatever the rest of the application wrote,
    while fields they did touch win (they just pressed OK). A key present in
    *baseline* and absent from *edited* is a deletion and is removed from
    *live*. Lists are values, not containers, and are replaced whole.

    Returns the dotted paths that were written, for logging.
    """
    changed: list[str] = []
    _merge_changes(live, baseline, edited, (), changed)
    return changed


def _merge_changes(
    live: dict, baseline, edited, path: tuple[str, ...], changed: list[str]
) -> None:
    base_map = baseline if isinstance(baseline, dict) else {}
    edit_map = edited if isinstance(edited, dict) else {}

    for key, edited_value in edit_map.items():
        here = path + (str(key),)
        base_value = base_map.get(key, _UNSET)
        if (
            here not in _ATOMIC_PREF_SUBTREES
            and isinstance(edited_value, dict)
            and isinstance(base_value, dict)
        ):
            target = live.get(key)
            if isinstance(target, dict):
                _merge_changes(target, base_value, edited_value, here, changed)
                continue
            # Nothing to merge into: recurse into a scratch dict and attach it
            # only if the edit actually wrote something, so an unchanged
            # subtree never materialises as an empty container in `live`.
            scratch: dict = {}
            before = len(changed)
            _merge_changes(scratch, base_value, edited_value, here, changed)
            if len(changed) > before:
                live[key] = scratch
            continue
        if base_value is _UNSET or not _pref_value_equal(base_value, edited_value):
            live[key] = copy.deepcopy(edited_value)
            changed.append(".".join(here))

    for key in list(base_map):
        if key in edit_map:
            continue
        # Present when the editor opened, gone when it accepted: a deletion.
        live.pop(key, None)
        changed.append(".".join(path + (str(key),)))


def _pref_value_equal(a, b) -> bool:
    """Equality that also notices a reordering.

    ``{"A": 1, "B": 2} == {"B": 2, "A": 1}`` is True in Python, but for an
    atomic subtree such as ``colors.solid`` the key order *is* the setting — it
    drives every solid-colour menu — so a pure reorder has to read as a change.
    """
    if isinstance(a, dict) and isinstance(b, dict):
        if list(a.keys()) != list(b.keys()):
            return False
        return all(_pref_value_equal(a[k], b[k]) for k in a)
    return a == b


class _Unset:
    __slots__ = ()


_UNSET = _Unset()


def default_prefs() -> dict:
    """A fresh preference set: ``DEFAULT_PREFS`` with every migration pre-recorded.

    Used when nothing is saved yet, so a new install gets exactly the declared
    defaults. See :data:`_MIGRATION_KEYS` for why the migrations are skipped.
    """
    prefs = copy.deepcopy(DEFAULT_PREFS)
    prefs["_migrations"] = {key: True for key in _MIGRATION_KEYS}
    return _migrate_prefs(prefs)


def _migrate_prefs(prefs: dict) -> dict:
    """Move older built-in defaults to the current shortcut layout.

    Only the guarded ``_migrations`` blocks below rewrite values; everything before
    them is ``setdefault``-style and is a no-op against a current preference set.
    """
    shortcuts = prefs.setdefault("shortcuts", {})
    shortcuts.setdefault("focus_main_window", "Shift+V")
    if shortcuts.get("open_msr") == "Ctrl+Shift+O":
        shortcuts["open_msr"] = ""
    shortcuts.setdefault("brightness_contrast", "Shift+C")
    shortcuts.setdefault("preferences", "Shift+P")
    shortcuts.setdefault("dataset_manager", "Ctrl+D")
    if shortcuts.get("show_info") == "I":
        shortcuts["show_info"] = "Ctrl+I"
    if shortcuts.get("attribute_plot") == "Ctrl+3":
        shortcuts["attribute_plot"] = "Ctrl+1"
    if shortcuts.get("scatter_plot") == "Ctrl+1":
        shortcuts["scatter_plot"] = "Ctrl+3"
    attrs = prefs.setdefault("attributes", {})
    attrs.setdefault("computed", ["idx", "siz", "dst", "dur", "len", "spd", "dt", "tim_trace", "den"])
    enabled = list(attrs.get("enabled", []))
    if "sta" not in enabled:
        enabled.append("sta")
    attrs["enabled"] = enabled
    computed = ["siz" if name == "nLoc" else name for name in attrs.get("computed", [])]
    for name in ("idx", "siz", "dst", "dur", "len", "spd", "dt", "tim_trace", "den"):
        if name not in computed:
            computed.append(name)
    attrs["computed"] = computed

    migrations = prefs.setdefault("_migrations", {})

    # Establish the extension-layer keys on genuinely old saved preferences.
    # Normal loading already merges DEFAULT_PREFS first, but keeping the
    # migration explicit also makes direct/headless migration calls complete.
    if not migrations.get("v047_extension_layer_defaults"):
        plugin = prefs.setdefault("plugin", {})
        for key in (
            "paths",
            "scan_user_dir",
            "confirmed_dirs",
            "user_lib_paths",
            "user_lib_enabled",
            "installed_packages",
        ):
            plugin.setdefault(key, copy.deepcopy(DEFAULT_PREFS["plugin"][key]))
        migrations["v047_extension_layer_defaults"] = True

    # Preferences are the one established persisted representation of this
    # setting. Preserve choices saved by releases that used the old terminology,
    # then remove those keys so all live state uses the canonical names. Recipe
    # and dataset metadata are intentionally not aliased: those formats are not
    # yet stable and should start with the correct schema.
    legacy_v036 = migrations.pop("v036_fixed_rimf_default", None)
    if legacy_v036 is not None:
        migrations.setdefault(
            "v036_fixed_z_scaling_factor_default", bool(legacy_v036)
        )
    data = prefs.setdefault("data", {})
    plot = prefs.setdefault("plot", {})
    if "compute_rimf" in data:
        data["estimate_z_scaling_factor"] = bool(data.pop("compute_rimf"))
    if "use_fixed_rimf" in plot:
        plot["use_fixed_z_scaling_factor"] = bool(plot.pop("use_fixed_rimf"))
    if "rimf_value" in plot:
        plot["z_scaling_factor"] = float(plot.pop("rimf_value"))
    if not migrations.get("v021_compute_show_defaults"):
        data = prefs.setdefault("data", {})
        data["estimate_z_scaling_factor"] = True
        data["compute_loc_prec"] = True
        data["compute_local_density"] = True
        data["show_data_info"] = True
        data["show_attr_plot"] = False
        data["show_render"] = True
        migrations["v021_compute_show_defaults"] = True
    # The on-startup update check is now opt-in. The previous default was ON and
    # got persisted implicitly (not an explicit choice), so reset it once so no
    # install reaches out to GitHub on startup unless the user re-enables it.
    if not migrations.get("v035_update_check_optin"):
        prefs.setdefault("file", {})["check_updates_on_startup"] = False
        migrations["v035_update_check_optin"] = True
    # Project-wide Z scaling policy: ordinary real MINFLUX loads use the
    # established factor 0.67. Estimation remains an explicit opt-in.
    if not migrations.get("v036_fixed_z_scaling_factor_default"):
        prefs.setdefault("data", {})["estimate_z_scaling_factor"] = False
        plot = prefs.setdefault("plot", {})
        plot["use_fixed_z_scaling_factor"] = True
        plot["z_scaling_factor"] = 0.67
        migrations["v036_fixed_z_scaling_factor_default"] = True
    if not migrations.get("v037_metric_overlay_alignment_steps"):
        plot = prefs.setdefault("plot", {})
        plot.pop("render_alignment_translation_px", None)
        plot["render_alignment_translation_nm"] = 1.0
        for key in ("render_alignment_rotation_deg", "scatter_alignment_rotation_deg"):
            if float(plot.get(key, 0.5)) == 0.5:
                plot[key] = 0.1
        migrations["v037_metric_overlay_alignment_steps"] = True
    if not migrations.get("v043_msr_export_opt_in"):
        # The .msr writer is reverse-engineered from the container, so it became
        # opt-in rather than on by default. An existing installation has "msr"
        # in its saved list only because it was the old default, not because the
        # user chose it -- so retire it, and .npz with it (retired as a save
        # format). Since 10 December 2026 no menu offers .msr at all (the writer
        # is script-only and experimental), so this now only tidies old lists.
        data = prefs.setdefault("data", {})
        formats = data.get("export_formats")
        if isinstance(formats, list):
            data["export_formats"] = [f for f in formats if f not in {"msr", "npz"}]
        migrations["v043_msr_export_opt_in"] = True
    if not migrations.get("v045_jet_iteration_colours"):
        # The stacked-iteration palette became ``jet`` sampled at TEN points.
        # Eleven stops over a ten-iteration sequence made the index expression
        # in ``colors.iteration_color`` skip a stop, so the drawn series stopped matching
        # the legend. Replace a saved palette only while it is still one of the
        # sets this application shipped, so a customised one survives -- and
        # delete the now-surplus 11th key explicitly, because a saved value
        # wins over the defaults and would otherwise linger forever.
        from ..colors import DEFAULT_COLOR_PREFS

        shipped = (
            {   # v044: the 11-stop saturated rainbow
                "1st": [0, 0, 255, 255], "2nd": [0, 102, 255, 255],
                "3rd": [0, 204, 255, 255], "4th": [0, 255, 204, 255],
                "5th": [0, 255, 102, 255], "6th": [0, 255, 0, 255],
                "7th": [102, 255, 0, 255], "8th": [204, 255, 0, 255],
                "9th": [255, 204, 0, 255], "10th": [255, 102, 0, 255],
                "11th": [255, 0, 0, 255],
            },
            {   # v042: viridis sampled at 10 points
                "1st": [68, 1, 84, 255], "2nd": [71, 39, 119, 255],
                "3rd": [62, 74, 136, 255], "4th": [49, 104, 142, 255],
                "5th": [37, 130, 142, 255], "6th": [32, 157, 136, 255],
                "7th": [53, 183, 121, 255], "8th": [108, 204, 89, 255],
                "9th": [180, 221, 44, 255], "10th": [253, 231, 37, 255],
            },
            {   # the categorical tab10 set that preceded both
                "1st": [31, 119, 180, 255], "2nd": [255, 127, 14, 255],
                "3rd": [44, 160, 44, 255], "4th": [214, 39, 40, 255],
                "5th": [148, 103, 189, 255], "6th": [140, 86, 75, 255],
                "7th": [227, 119, 194, 255], "8th": [127, 127, 127, 255],
                "9th": [188, 189, 34, 255], "10th": [23, 190, 207, 255],
            },
        )
        series = (
            prefs.setdefault("colors", {})
            .setdefault("functions", {})
            .get("Iteration series")
        )
        if isinstance(series, dict) and any(
            all(list(series.get(key, [])) == value for key, value in old_set.items())
            for old_set in shipped
        ):
            prefs["colors"]["functions"]["Iteration series"] = copy.deepcopy(
                DEFAULT_COLOR_PREFS["functions"]["Iteration series"]
            )
        migrations["v045_jet_iteration_colours"] = True
    if not migrations.get("v046_drop_surplus_iteration_stops"):
        # Drop any stop the palette no longer defines — unconditionally, and
        # regardless of whether the palette was customised.
        #
        # ⚠ ORDER MATTERS: this must run AFTER ``v045``, which replaces a
        # palette that still exactly matches a shipped set. Pruning first would
        # strip the 11th stop, so the 11-stop rainbow no longer matched and
        # v045 would leave the old colours in place.
        #
        # ⚠ ``v045`` only rewrote a palette that still matched a set this
        # application shipped, so as not to discard a user's own colours. But an
        # 11th stop is never legitimate: it existed only while the shipped
        # palette had eleven, and the bug it caused is about the *count*, not
        # the colours (``colors.iteration_color`` indexes ``round(k/(n-1) * (len-1))``,
        # which skips a stop when eleven of them span ten iterations). A
        # customised palette therefore kept the surplus row forever, because
        # ``_merge`` preserves a saved key the defaults do not have.
        from ..colors import DEFAULT_COLOR_PREFS

        known = set(DEFAULT_COLOR_PREFS["functions"]["Iteration series"])
        series = (
            prefs.setdefault("colors", {})
            .setdefault("functions", {})
            .get("Iteration series")
        )
        if isinstance(series, dict):
            for key in [name for name in series if name not in known]:
                series.pop(key, None)
        migrations["v046_drop_surplus_iteration_stops"] = True
    if not migrations.get("v044_rainbow_iteration_colours"):
        # The stacked-iteration palette became an 11-stop saturated rainbow
        # (blue -> red, one stop per iteration of a standard sequence). Saved
        # colours win over defaults, so an existing installation would keep the
        # viridis ramp forever -- replace it only while it is still exactly that
        # ramp (or the tab10 set that preceded it), so a customised palette
        # survives. A 10-key saved palette also gains the 11th stop from the
        # defaults through the ordinary merge; that is intended.
        from ..colors import DEFAULT_COLOR_PREFS

        superseded = (
            {   # v042: viridis sampled at 10 points
                "1st": [68, 1, 84, 255], "2nd": [71, 39, 119, 255],
                "3rd": [62, 74, 136, 255], "4th": [49, 104, 142, 255],
                "5th": [37, 130, 142, 255], "6th": [32, 157, 136, 255],
                "7th": [53, 183, 121, 255], "8th": [108, 204, 89, 255],
                "9th": [180, 221, 44, 255], "10th": [253, 231, 37, 255],
            },
            {   # the categorical tab10 set that preceded it
                "1st": [31, 119, 180, 255], "2nd": [255, 127, 14, 255],
                "3rd": [44, 160, 44, 255], "4th": [214, 39, 40, 255],
                "5th": [148, 103, 189, 255], "6th": [140, 86, 75, 255],
                "7th": [227, 119, 194, 255], "8th": [127, 127, 127, 255],
                "9th": [188, 189, 34, 255], "10th": [23, 190, 207, 255],
            },
        )
        series = (
            prefs.setdefault("colors", {})
            .setdefault("functions", {})
            .get("Iteration series")
        )
        if isinstance(series, dict) and any(
            all(list(series.get(key, [])) == value for key, value in old_set.items())
            for old_set in superseded
        ):
            prefs["colors"]["functions"]["Iteration series"] = copy.deepcopy(
                DEFAULT_COLOR_PREFS["functions"]["Iteration series"]
            )
        migrations["v044_rainbow_iteration_colours"] = True
    if not migrations.get("v042_linear_iteration_colours"):
        # The stacked-iteration palette became a sequential ramp. Saved colours
        # win over defaults, so an existing installation would keep the old
        # categorical set forever — but only replace it when it is still that
        # set, so a deliberately customised palette survives.
        from ..colors import DEFAULT_COLOR_PREFS

        legacy = {
            "1st": [31, 119, 180, 255], "2nd": [255, 127, 14, 255],
            "3rd": [44, 160, 44, 255], "4th": [214, 39, 40, 255],
            "5th": [148, 103, 189, 255], "6th": [140, 86, 75, 255],
            "7th": [227, 119, 194, 255], "8th": [127, 127, 127, 255],
            "9th": [188, 189, 34, 255], "10th": [23, 190, 207, 255],
        }
        series = (
            prefs.setdefault("colors", {})
            .setdefault("functions", {})
            .get("Iteration series")
        )
        if isinstance(series, dict) and all(
            list(series.get(key, [])) == value for key, value in legacy.items()
        ):
            prefs["colors"]["functions"]["Iteration series"] = copy.deepcopy(
                DEFAULT_COLOR_PREFS["functions"]["Iteration series"]
            )
        migrations["v042_linear_iteration_colours"] = True
    if not migrations.get("v041_global_rgba_colours"):
        # Consolidate the old name + separate-alpha fields into the one RGBA
        # registry.  The merge step has already supplied the new defaults, while
        # saved legacy keys remain available here for a lossless one-time move.
        plot = prefs.setdefault("plot", {})
        colors = normalize_color_preferences(prefs.get("colors", {}))

        def legacy_rgba(name_key: str, fallback, alpha: int = 255):
            rgba = normalize_rgba(plot.get(name_key, fallback), fallback)
            return [rgba[0], rgba[1], rgba[2], max(0, min(255, int(alpha)))]

        if "roi_color" in plot or "roi_transparency" in plot:
            transparency = max(0, min(100, int(plot.get("roi_transparency", 50))))
            colors["viewer"]["roi"] = legacy_rgba(
                "roi_color", "Yellow", round(255 * (100 - transparency) / 100)
            )
        if "filter_range_color" in plot or "filter_range_alpha" in plot:
            opacity = max(0, min(100, int(plot.get("filter_range_alpha", 45))))
            colors["viewer"]["filter_range"] = legacy_rgba(
                "filter_range_color", "Green", round(255 * opacity / 100)
            )
        if "filter_bounds_color" in plot:
            colors["viewer"]["filter_bounds"] = legacy_rgba(
                "filter_bounds_color", "Green"
            )
            colors["viewer"]["filter_text"] = list(colors["viewer"]["filter_bounds"])
        old_overlay = plot.get("overlay_colors")
        if isinstance(old_overlay, (list, tuple)):
            for index, value in enumerate(old_overlay[:6]):
                colors["viewer"]["overlay"][index] = list(normalize_rgba(value))

        prefs["colors"] = normalize_color_preferences(colors)
        for key in (
            "attr_cmap", "roi_color", "roi_transparency", "filter_range_color",
            "filter_range_alpha", "filter_bounds_color", "overlay_colors",
        ):
            plot.pop(key, None)
        migrations["v041_global_rgba_colours"] = True
    return prefs


# ---------------------------------------------------------------------------
# AppState
# ---------------------------------------------------------------------------

class DatasetEvents(QObject):
    """The typed dataset events of an ``AppState`` (``core/dataset_events.py``).

    The one way a dataset change is announced. Each event names its dataset
    by key, never by position, because a position shifts whenever an earlier
    dataset closes. ``active_changed`` fires only when the active *dataset*
    changes, not when closing an earlier dataset merely shifts its position
    (``removed`` says what moved).
    """

    added = pyqtSignal(object)                  # DatasetAdded
    removed = pyqtSignal(object)                # DatasetRemoved
    active_changed = pyqtSignal(object)         # ActiveDatasetChanged
    filter_changed = pyqtSignal(object)         # DatasetChanged
    attributes_changed = pyqtSignal(object)     # DatasetChanged
    roi_selection_changed = pyqtSignal(object)  # DatasetChanged
    calibration_changed = pyqtSignal(object)    # DatasetChanged
    overlay_transform_changed = pyqtSignal(object)  # DatasetChanged
    overlay_manual_alignment_requested = pyqtSignal(object)  # ManualAlignmentRequested


class AppState(QObject):
    """
    Single source of truth for all application state.

    Signals
    -------
    dataset_events
        Every dataset notification -- added, removed, active changed, and
        changes to a dataset's filter, attributes, ROI selection, Z scaling
        factor or overlay transform -- as a typed event that names the dataset
        by key (:class:`DatasetEvents`). The ``notify_*`` methods take a
        position and announce the dataset that is there.
    tracking_playhead_changed(dataset, trace_id, trace_time, source)
        Synchronizes an explicitly selected trace and trace-relative playhead
        between tracking-aware views. ``source`` prevents feedback loops.
    status_message(str)
        Short text for the main-window status bar.
    """

    tracking_playhead_changed = pyqtSignal(object, object, float, object)
    colors_changed = pyqtSignal(object)  # {paths, previous, current}
    recent_files_changed = pyqtSignal()
    #: The shared colormap list was reordered (LUT ▸ Custom ▸ Reorder…), so
    #: every long-lived colormap selector should rebuild itself.
    colormap_order_changed = pyqtSignal()
    status_message  = pyqtSignal(str)
    log_message     = pyqtSignal(str, str)  # (message, level)
    progress_log    = pyqtSignal(str, bool)  # (bar text, final) — refreshing line

    # ------------------------------------------------------------------
    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.dataset_events = DatasetEvents(self)
        self._datasets: list[MinfluxDataset] = []
        # Each dataset's key, in list order (stabilization Phase 3). The active
        # dataset is tracked by key; ``_active_idx`` is derived from it.
        self._entries: list[DatasetEntry] = []
        self._active_key: DatasetKey | None = None
        self._key_counter = itertools.count(1)
        self._data_revisions: dict[DatasetKey, int] = {}
        self.prefs: dict = self._load_prefs()
        configure_job_resources(self.prefs)
        self.coordinates = CoordinateService(cache_budget_bytes(
            self.prefs.get("data", {}).get("coordinate_cache_percent", DEFAULT_CACHE_PERCENT)))
        configure_colors(self.prefs)
        from ..colormaps import configure_colormap_order, configure_custom_colormaps
        configure_custom_colormaps(
            self.prefs.get("plot", {}).get("custom_colormaps", {})
        )
        # After the custom maps: the order refers to them by name.
        configure_colormap_order(
            self.prefs.get("plot", {}).get("colormap_order", []),
            self.prefs.get("plot", {}).get("colormap_fold_solids", True),
        )

        # Processing-history journal — used by the Generate Method Text plugin.
        from .processing_journal import ProcessingJournal
        self.journal = ProcessingJournal()
        # Macro recording renders the same structured event stream as Python.
        # It starts disabled; the recorder window/API will own the user-facing
        # start/stop lifecycle in the next milestone.
        from .recorder import Recorder
        self.recorder = Recorder(self.journal)
        # Retained log history (used by Generate Method Text to let the user pick
        # the events relevant to a dataset). Each entry is tagged with the active
        # dataset at emit time, so multi-dataset sessions stay attributable.
        self._log_history: list[dict] = []
        self._log_history_max = 5000
        from .roi import RoiStore
        self.rois = RoiStore(self)
        from ..scripting import create_facade
        self.mfv = create_facade(self)
        # Runtime-only startup probe populated by ``minflux_viewer.__main__``.
        # Tests and embedders that construct AppState without a QApplication
        # leave it as None; viewers then retain their existing lazy checks.
        self.gpu_capabilities = None
        # Batch importers can flip this while adding multiple datasets, then
        # open one grouped render view after the batch is complete.
        self.suspend_auto_render: bool = False

    # ------------------------------------------------------------------
    # Read-only accessors
    # ------------------------------------------------------------------

    @property
    def datasets(self) -> list[MinfluxDataset]:
        return self._datasets

    @property
    def active_idx(self) -> int | None:
        return self._active_idx

    @property
    def active_dataset(self) -> MinfluxDataset | None:
        if self._active_idx is None:
            return None
        return self._datasets[self._active_idx]

    def __len__(self) -> int:
        return len(self._datasets)

    def __getitem__(self, idx: int) -> MinfluxDataset:
        return self._datasets[idx]

    # ------------------------------------------------------------------
    # Dataset keys (internal; see core/dataset_key.py)
    # ------------------------------------------------------------------

    @property
    def entries(self) -> tuple[DatasetEntry, ...]:
        """Every open dataset with its key, in list order."""
        return tuple(self._registry())

    @property
    def active_key(self) -> DatasetKey | None:
        self._registry()
        return self._active_key

    def key_at(self, idx: int) -> DatasetKey | None:
        """The key of the dataset at position *idx*, or None past either end."""
        entries = self._registry()
        return entries[idx].key if 0 <= idx < len(entries) else None

    def index_of(self, key: DatasetKey | None) -> int | None:
        """The current position of the dataset with *key*, or None if closed."""
        for index, entry in enumerate(self._registry()):
            if entry.key == key:
                return index
        return None

    def dataset_for(self, key: DatasetKey | None) -> MinfluxDataset | None:
        index = self.index_of(key)
        return None if index is None else self._datasets[index]

    def key_of(self, dataset: object) -> DatasetKey | None:
        """The key of *dataset* (matched by identity), or None if not open."""
        for entry in self._registry():
            if entry.dataset is dataset:
                return entry.key
        return None

    def index_of_dataset(self, dataset: object) -> int | None:
        """The current position of *dataset* (by identity), or None if not open.

        Never ``self.datasets.index(dataset)`` or ``dataset in self.datasets``:
        those compare datasets field by field, and for two that agree on their
        first fields that reaches a numpy array and raises.
        """
        key = self.key_of(dataset)
        return None if key is None else self.index_of(key)

    @property
    def _active_idx(self) -> int | None:
        """The active dataset's position, derived from its key.

        Private: the ``notify_*`` methods and :meth:`log` take a position and
        resolve it here. Assigning selects the key at that position.
        """
        key = self.active_key
        return None if key is None else self.index_of(key)

    @_active_idx.setter
    def _active_idx(self, idx: int | None) -> None:
        if idx is None:
            self._active_key = None
            return
        entries = self._registry()
        if not 0 <= idx < len(entries):
            raise IndexError(f"no dataset at position {idx}")
        self._active_key = entries[idx].key

    def _announce_active_change(self, previous: DatasetKey | None) -> None:
        """Emit ``dataset_events.active_changed`` if the active dataset changed."""
        key = self._active_key
        if key != previous:
            self.dataset_events.active_changed.emit(ActiveDatasetChanged(
                key=key, dataset=self.dataset_for(key), previous_key=previous))

    def _announce_removal(self, entry: DatasetEntry, old_index: int) -> None:
        """Emit ``dataset_events.removed``; the registry is settled by then."""
        self._data_revisions.pop(entry.key, None)
        self.dataset_events.removed.emit(DatasetRemoved(
            key=entry.key, dataset=entry.dataset, old_index=old_index,
            new_active_key=self._active_key))

    def _announce_change(
            self, signal: pyqtBoundSignal, idx: int, aspect: ChangeAspect) -> None:
        """Emit a typed change for the dataset at *idx*, if there is one there."""
        key = self.key_at(idx)
        if key is not None:
            if aspect in (ChangeAspect.FILTER, ChangeAspect.ATTRIBUTES, ChangeAspect.CALIBRATION):
                self._data_revisions[key] = self.data_revision(key) + 1
            signal.emit(DatasetChanged(key=key, dataset=self._datasets[idx], aspect=aspect))

    def data_revision(self, key: DatasetKey) -> int:
        """Runtime revision for worker inputs; never persisted or public API."""
        return self._data_revisions.get(key, 0)

    def _new_key(self) -> DatasetKey:
        return DatasetKey(next(self._key_counter))

    def _registry(self) -> list[DatasetEntry]:
        """The key registry, brought back in line if the list was edited directly.

        Only ``add_dataset`` and ``remove_dataset`` are meant to change the
        list, and they keep the registry in step. Tests edit ``datasets``
        directly, so an edit made that way is reconciled here: keys follow the
        datasets by identity, anything new gets a new key (a dataset listed
        twice gets two), and if the active dataset was replaced or removed
        that way, its position stays active, as the index this replaces did.
        """
        entries = self._entries
        if len(entries) == len(self._datasets) and all(
                entry.dataset is ds for entry, ds in zip(entries, self._datasets)):
            return entries
        old_active = next(
            (i for i, entry in enumerate(entries) if entry.key == self._active_key), None)
        unclaimed = {id(entry.dataset): entry for entry in entries}
        rebuilt = []
        for ds in self._datasets:
            entry = unclaimed.pop(id(ds), None)
            if entry is None or entry.dataset is not ds:
                entry = DatasetEntry(self._new_key(), ds)
            rebuilt.append(entry)
        self._entries = rebuilt
        live_keys = {entry.key for entry in rebuilt}
        for entry in entries:
            if entry.key not in live_keys:
                self._data_revisions.pop(entry.key, None)
                self.coordinates.detach(entry.key)
        for entry in rebuilt:
            self.coordinates.attach(entry.dataset, entry.key)
        if self._active_key is not None and all(
                entry.key != self._active_key for entry in rebuilt):
            if old_active is not None and rebuilt:
                self._active_key = rebuilt[min(old_active, len(rebuilt) - 1)].key
            else:
                self._active_key = None
        return rebuilt

    # ------------------------------------------------------------------
    # Dataset management
    # ------------------------------------------------------------------

    def add_dataset(self, dataset: MinfluxDataset) -> int:
        """
        Append *dataset*, make it active, and return its index.

        If a dataset with the same file path is already loaded, switches
        to it instead of loading a duplicate.
        """
        for i, ds in enumerate(self._datasets):
            if ds.file.path == dataset.file.path:
                self.set_active(i)
                self.status_message.emit(f"Already loaded: {dataset.name}")
                self.log(f"Already loaded: {dataset.name}", "WARN")
                return i

        self._registry()
        previous = self._active_key
        key = self._new_key()
        self._datasets.append(dataset)
        self._entries.append(DatasetEntry(key, dataset))
        self.coordinates.attach(dataset, key)
        idx = len(self._datasets) - 1
        # IMPORTANT: set the active dataset BEFORE announcing the addition, so
        # handlers that query active_dataset (e.g. MainWindow._show_render)
        # already see it.
        self._active_idx = idx
        self.dataset_events.added.emit(DatasetAdded(key=key, dataset=dataset, index=idx))
        self._announce_active_change(previous)
        self.status_message.emit(f"Active: {dataset.summary()}")
        recent_path = dataset.file.recent_path or dataset.file.path
        self._record_recent(recent_path)
        self.log(
            f"Loaded: {dataset.name}  |  {dataset.prop.num_loc:,} loc  |  "
            f"{dataset.prop.num_traces:,} traces  |  {dataset.prop.num_dim}D"
        )
        # Note MINFLUX kind + missing quality attributes (efo/cfr/dcr/fbg).
        try:
            from .dataset_kind import QUALITY_ATTRS, is_minflux
            if not is_minflux(dataset):
                self.log(
                    f"'{dataset.name}' is a non-MINFLUX dataset (no trace id) — "
                    "MINFLUX-specific analyses are disabled.", "WARN")
            else:
                missing = [a for a in QUALITY_ATTRS if dataset.attr.get(a) is None]
                if missing:
                    self.log(
                        f"'{dataset.name}': MINFLUX quality attributes missing "
                        f"({', '.join(missing)}) — quality filtering on these is "
                        "unavailable.", "WARN")
        except Exception:  # An optional warning must not undo dataset admission.
            logging.getLogger(__name__).exception("Could not report dataset quality")
        # Record to processing journal for the methods-text generator
        try:
            self.journal.add(
                "load",
                f"Loaded dataset '{dataset.name}'",
                num_loc=int(dataset.prop.num_loc),
                num_traces=int(dataset.prop.num_traces),
                num_dim=int(dataset.prop.num_dim),
                source=str(dataset.file.path),
            )
        except Exception:  # Journal callbacks run after dataset admission.
            logging.getLogger(__name__).exception("Could not record dataset load")
        # Parseable, dataset-tagged load summary for the method-text generator.
        try:
            md = dataset.metadata
            container = md.get("source_format")
            ver = md.get("source_version", "?")
            ver_str = f"{ver} ({container})" if container else str(ver)
            n_itr = md.get("raw_num_itr", 1)
            valid = md.get("valid_num_loc", dataset.prop.num_loc)
            self.log(
                f"Loaded dataset '{dataset.name}': {valid:,} valid locs, {n_itr} iteration(s), "
                f"{dataset.prop.num_traces} trace(s), {dataset.prop.num_dim}D [{ver_str}].",
                dataset_idx=idx,
            )
        except Exception:  # Presentation callbacks do not own admitted data.
            logging.getLogger(__name__).exception("Could not report dataset load")
        return idx

    def remove_dataset(self, idx: int) -> None:
        """Remove the dataset at *idx* and keep the active dataset tracked.

        Closing a dataset listed before the active one shifts the active one
        down without changing which dataset it is; closing the active one makes
        the dataset that takes its place (or, for the last one, the one before
        it) active, and that change is announced.

        The new active dataset is settled BEFORE the removal is announced, as
        ``add_dataset`` does, because removal handlers read ``active_dataset``.
        """
        if not (0 <= idx < len(self._datasets)):
            return

        old_active = self._active_idx
        previous = self._active_key
        self._datasets.pop(idx)
        entry = self._entries.pop(idx)
        self.coordinates.detach(entry.key)

        if not self._datasets:
            self._active_idx = None
            self._announce_removal(entry, idx)
            self._announce_active_change(previous)
            self.status_message.emit("No data loaded.")
            self.log("All datasets removed.", "INFO")
            return

        new_active = old_active
        if old_active is not None:
            if idx < old_active:
                new_active = old_active - 1
            elif idx == old_active:
                new_active = min(old_active, len(self._datasets) - 1)
        self._active_idx = new_active
        self._announce_removal(entry, idx)

        if new_active is not None and (new_active != old_active or idx == old_active):
            self._announce_active_change(previous)   # nothing when only its position moved
            self.status_message.emit(
                f"Active: {self._datasets[new_active].summary()}")

    def set_active(self, idx: int | None) -> None:
        """Make the dataset at *idx* the active one (None, or a position past
        the end, is ignored: a window whose dataset has closed asks with None)."""
        if idx is None or not (0 <= idx < len(self._datasets)):
            return
        if self._active_idx == idx:
            return
        previous = self._active_key
        self._active_idx = idx
        self._announce_active_change(previous)
        self.status_message.emit(f"Active: {self._datasets[idx].summary()}")

    def notify_filter_changed(self, idx: int | None = None) -> None:
        """
        Notify all views that the filter mask has changed.
        Call this after modifying ``dataset.filter_mask`` directly.
        """
        if idx is None:
            idx = self._active_idx
        if idx is not None:
            self._announce_change(
                self.dataset_events.filter_changed, idx, ChangeAspect.FILTER)

    def notify_attributes_changed(self, idx: int | None = None) -> None:
        """Notify attribute/filter windows that dataset columns changed."""
        if idx is None:
            idx = self._active_idx
        if idx is not None:
            self._announce_change(
                self.dataset_events.attributes_changed, idx, ChangeAspect.ATTRIBUTES)

    def notify_roi_selection_changed(self, idx: int | None = None) -> None:
        """Notify views that cached ROI selection masks changed."""
        if idx is None:
            idx = self._active_idx
        if idx is not None:
            self._announce_change(
                self.dataset_events.roi_selection_changed, idx, ChangeAspect.ROI_SELECTION)

    def notify_calibration_changed(self, idx: int | None = None) -> None:
        """Notify views that a dataset's Z scaling factor changed so
        geometry-dependent displays re-pull the calibrated coordinates."""
        if idx is None:
            idx = self._active_idx
        if idx is not None:
            self._announce_change(
                self.dataset_events.calibration_changed, idx, ChangeAspect.CALIBRATION)

    def notify_overlay_transform_changed(self, idx: int | None = None) -> None:
        """Notify coordinate views that a dataset's live overlay transform changed."""
        if idx is None:
            idx = self._active_idx
        if idx is not None:
            self._announce_change(
                self.dataset_events.overlay_transform_changed, idx, ChangeAspect.OVERLAY_TRANSFORM)

    def request_overlay_manual_alignment(self, idx: int | None = None) -> None:
        """Ask the UI to enter interactive overlay alignment for a dataset."""
        if idx is None:
            idx = self._active_idx
        if idx is not None:
            key = self.key_at(idx)
            if key is not None:
                self.dataset_events.overlay_manual_alignment_requested.emit(
                    ManualAlignmentRequested(key=key, dataset=self._datasets[idx]))

    def log(
        self,
        message: str,
        level: str = "INFO",
        *,
        dataset_idx: int | None = None,
        method_data: dict | None = None,
    ) -> None:
        """
        Post a message to the log window.

        Log messages go to the structured event Log window only.
        Raw stdout/stderr (including ``print()`` and tracebacks) is shown
        in the separate Console window.

        Parameters
        ----------
        message:
            Human-readable description of the event.
        level:
            One of "INFO", "WARN", "ERROR", "DEBUG".
        method_data:
            Optional structured, run-specific provenance retained with the log
            event for Generate Method Text. It is not shown in the Log window.

        The event records its dataset (*dataset_idx*, else the active one) by
        key, with a snapshot of what the method-text rules read
        (``core/log_attribution.py``). ``dataset_idx`` stays in the event as
        the position it had *then*; it is history, not a way to find the
        dataset now.
        """
        from datetime import datetime

        from .log_attribution import attribution_snapshot
        idx = self._active_idx if dataset_idx is None else dataset_idx
        key = ds = snapshot = None
        if idx is not None:
            key = self.key_at(idx)
        if idx is not None and key is not None:
            ds = self._datasets[idx]
            try:
                snapshot = attribution_snapshot(self, idx)
            except Exception as exc:  # noqa: BLE001 -- a log call must not fail on this
                import sys
                print(f"Log attribution snapshot failed for {key}: {exc!r}", file=sys.stderr)
        event = {
            "time": datetime.now(),
            "level": str(level),
            "message": str(message),
            "dataset_idx": idx,
            "dataset_name": ds.name if ds is not None else None,
            "dataset_key": key,
            "dataset_snapshot": snapshot,
        }
        if method_data is not None:
            event["method_data"] = copy.deepcopy(method_data)
        self._log_history.append(event)
        if len(self._log_history) > self._log_history_max:
            del self._log_history[: len(self._log_history) - self._log_history_max]
        self.log_message.emit(message, level)

    @property
    def log_history(self) -> list[dict]:
        """All retained log events (oldest first), each tagged with its dataset
        as it was when the event was written (see :meth:`log`)."""
        return list(self._log_history)

    def log_progress(self, text: str, *, final: bool = False) -> None:
        """Update the single refreshing progress line in the Log window.

        ``final=True`` freezes the line (e.g. the DONE bar) so the next progress
        starts fresh. Prefer :meth:`task` for the common header + bar pattern.
        """
        self.progress_log.emit(text, final)

    def status_progress(self, header: str, fraction: float | None = None) -> None:
        """Push a concise progress line to the **main-window status bar** so a
        long computation can be traced there (not just in the Log window).

        ``fraction`` (0..1) appends a percentage; omit it for an indeterminate
        "<header>…" line. Safe to call from a signal slot on the GUI thread."""
        head = str(header).rstrip("… ").rstrip(".")
        if fraction is None:
            self.status_message.emit(f"{head}…")
        else:
            pct = int(round(max(0.0, min(1.0, fraction)) * 100.0))
            self.status_message.emit(f"{head}…  {pct}%")

    @contextmanager
    def task(self, message: str):
        """Log *message* as a header, then a refreshing ASCII progress bar.

        ::

            with state.task(f"Computing FRC of dataset {ds.name}…") as t:
                for i in range(n):
                    ...
                    t.update((i + 1) / n)        # → "==========  N % =========="
            # the bar is finalized to DONE (or FAILED on exception) on exit
        """
        header = str(message).rstrip("… ").rstrip(".")
        self.log(message)
        self.log_progress(format_progress_bar(0.0))
        self.status_progress(header)
        handle = _TaskProgress(self, header)
        try:
            yield handle
        except BaseException:
            self.log_progress("=" * 10 + "  FAILED  " + "=" * 10, final=True)
            self.status_message.emit(f"{header}: failed.")
            raise
        else:
            self.log_progress(format_progress_bar(1.0, done=True), final=True)
            self.status_message.emit(f"{header}: done.")

    # ------------------------------------------------------------------
    # Preferences
    # ------------------------------------------------------------------

    def _load_prefs(self) -> dict:
        qs = QSettings("EMBL-IC", "MinfluxViewer")
        raw = qs.value("prefs", None)
        if raw:
            try:
                return _migrate_prefs(_merge(json.loads(raw), DEFAULT_PREFS))
            except (AttributeError, KeyError, TypeError, ValueError):
                logging.getLogger(__name__).exception("Invalid saved preferences; using defaults")
        return default_prefs()

    def save_prefs(self) -> None:
        configure_job_resources(self.prefs)
        self.coordinates.set_budget_bytes(cache_budget_bytes(
            self.prefs.get("data", {}).get("coordinate_cache_percent", DEFAULT_CACHE_PERCENT)))
        configure_colors(self.prefs)
        from ..colormaps import configure_colormap_order, configure_custom_colormaps
        configure_custom_colormaps(
            self.prefs.get("plot", {}).get("custom_colormaps", {})
        )
        # After the custom maps: the order refers to them by name.
        configure_colormap_order(
            self.prefs.get("plot", {}).get("colormap_order", []),
            self.prefs.get("plot", {}).get("colormap_fold_solids", True),
        )
        qs = QSettings("EMBL-IC", "MinfluxViewer")
        qs.setValue("prefs", json.dumps(self.prefs))

    def notify_color_preferences_changed(
        self, previous, *, solid_renames: dict[str, str] | None = None
    ) -> set[str]:
        """Normalize the current registry and emit one targeted-change payload."""
        old = normalize_color_preferences(previous)
        current = normalize_color_preferences(self.prefs.get("colors", {}))
        self.prefs["colors"] = current
        configure_colors(self.prefs)
        paths = changed_color_paths(old, current)
        if paths:
            self.colors_changed.emit({
                "paths": paths,
                "previous": old,
                "current": copy.deepcopy(current),
                "solid_renames": dict(solid_renames or {}),
            })
        return paths

    def apply_color_preferences(
        self, colors, *, solid_renames: dict[str, str] | None = None
    ) -> set[str]:
        """Persist a complete color draft and notify only affected consumers."""
        previous = normalize_color_preferences(self.prefs.get("colors", {}))
        self.prefs["colors"] = normalize_color_preferences(colors)
        self.save_prefs()
        return self.notify_color_preferences_changed(
            previous, solid_renames=solid_renames
        )

    def _record_recent(self, path: str) -> None:
        self.record_recent_file(path)

    def record_recent_file(self, path: str) -> None:
        """Remember an existing successfully opened/saved file for all file menus."""
        try:
            path_obj = Path(os.path.abspath(path))
        except (TypeError, ValueError):
            return
        if not (
            path_obj.is_file()
            or (path_obj.is_dir() and path_obj.suffix.lower() == ".zarr")
        ):
            return
        path = str(path_obj)
        # Compare spellings without contacting every stored volume/share or
        # converting a mapped drive to its UNC target on the GUI thread.
        key = os.path.normcase(path)
        recent = [item for item in self.prefs["file"].get("recent_files", [])
                  if isinstance(item, str) and os.path.normcase(os.path.abspath(item)) != key]
        recent.insert(0, path)
        # Remember up to MAX_RECENT_REMEMBERED silently; the menu only shows
        # ``num_file_history`` of them, so raising that preference later instantly
        # repopulates from this store. Dataset loads and script opens/saves share
        # this history; a failed read/write must not call this method.
        self.prefs["file"]["recent_files"] = recent[:MAX_RECENT_REMEMBERED]
        if self.prefs["file"].get("keep_last_folder", True):
            self.prefs["file"]["default_folder"] = str(path_obj.parent)
        self.save_prefs()
        self.recent_files_changed.emit()
