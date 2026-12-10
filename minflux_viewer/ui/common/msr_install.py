"""GUI-thread installation of complete MSR datasets and overlay load records."""
from __future__ import annotations

import uuid
from pathlib import Path

from minflux_viewer.core.open_resolution import report as report_open
from minflux_viewer.core.overlay import clear_overlay_assignment, overlay_color_cycle
from minflux_viewer.ui.common.qt_lifecycle import gui_action


@gui_action("Open MSR datasets")
def install_direct_acquisition(owner, datasets, parsed, path, messages):
    name = Path(path).name
    succeeded = False
    try:
        for message in messages:
            owner._state.log(message)
        if datasets:
            indices, existing = install_datasets(owner._state, owner, datasets, path)
            detail = f"{len(indices)} dataset(s), {len(existing)} already open"
            owner._status_label.setText(f"Opened {name}: {detail}.")
        elif parsed.get("image_series"):
            from minflux_viewer.core.obf_image_source import ObfImageSource
            owner._open_image_viewer(ObfImageSource(path), f"{Path(path).resolve()}#obf-images")
            detail = "in the image viewer"
        else:
            detail = "no datasets or viewable image series"
            owner._state.log(f"'{name}' contains {detail}.", "WARN")
        report_open("OPENED" if datasets or parsed.get("image_series") else "SKIPPED", name, detail)
        succeeded = True
    finally:
        if not succeeded:
            report_open("FAILED", name, "installing the parsed MSR acquisition")


def record_overlay(state, path, indices, *, alignment="none", reference=None, excluded=()):
    titles = [state.datasets[i].name.split(" | ", 1)[-1] for i in indices]
    reference = reference or titles[0]
    for i in indices:
        state.datasets[i].metadata.update(
            overlay_channels=titles, overlay_reference=reference,
            overlay_alignment_mode=alignment, overlay_bead_excluded=list(excluded))
    message = (f"MSR overlay loaded from '{Path(path).name}': {len(indices)} channel(s) "
               f"[{', '.join(titles)}]; reference channel '{reference}'; channel alignment: {alignment}")
    if alignment == "mbm info":
        message += (f"; beads: all but {len(excluded)} user-excluded ({list(excluded)})"
                    if excluded else "; beads: all available beads used")
    state.log(message + ".", dataset_idx=indices[0])


def install_datasets(state, owner, datasets, path, *, group=True, restore=False,
                     alignment="none", reference=None, excluded=(), report_overlay=True):
    """Use normal add_dataset/preferences; return new indices and existing titles."""
    indices, existing = [], []
    token = f"msr:{Path(path).resolve()}:{uuid.uuid4().hex}"
    colors = overlay_color_cycle(state.prefs)
    overlay_index = int(getattr(owner, "_next_overlay_index", 1))
    if owner is not None and group:
        owner._next_overlay_index = overlay_index + 1
    previous_suspend = getattr(state, "suspend_auto_render", False)
    grouped = group and len(datasets) > 1 and not restore
    restoring_groups = restore and any(dataset.state.get("overlay_id") for dataset in datasets)
    state.suspend_auto_render = previous_suspend or grouped or restoring_groups
    try:
        for order, dataset in enumerate(datasets):
            if restore:
                saved = dataset.state.get("overlay_id")
                if saved:
                    restored = f"{token}:{saved}"
                    dataset.state.update(overlay_id=restored, render_group_id=restored)
            elif group and len(datasets) > 1:
                dataset.state.update(overlay_id=token, render_group_id=token,
                                     overlay_index=overlay_index, overlay_order=order + 1)
                dataset.state.setdefault("overlay_lut", colors[order % len(colors)])
                dataset.state.setdefault("render_channel_lut", dataset.state["overlay_lut"])
                dataset.metadata.update(overlay_id=token, overlay_index=overlay_index)
            elif not restore:
                clear_overlay_assignment(dataset)
            index = state.add_dataset(dataset)
            if state.datasets[index] is dataset:
                indices.append(index)
            else:
                existing.append(dataset.name)
    finally:
        state.suspend_auto_render = previous_suspend
    if len(indices) == 1 and not restore:
        clear_overlay_assignment(state.datasets[indices[0]])
    if group and len(indices) > 1 and not restore and report_overlay:
        record_overlay(state, path, indices, alignment=alignment,
                       reference=reference, excluded=excluded)
    if (owner is not None and (grouped or restoring_groups) and indices
            and state.prefs.get("data", {}).get("show_render", True) and hasattr(owner, "_show_render")):
        shown = set()
        for index in indices:
            key = state.datasets[index].state.get("overlay_id") or index
            if key not in shown:
                owner._show_render(index)
                shown.add(key)
    return indices, existing
