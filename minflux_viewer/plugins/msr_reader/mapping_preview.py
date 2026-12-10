"""Confocal mapping QC on sampled source positions, without viewer registration."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PyQt6.QtWidgets import QDialog, QLabel, QMessageBox

from minflux_viewer.core.confocal_mapping import (
    detect_confocal_candidates,
    discover_confocal_candidates,
    load_confocal_candidate_array,
    sample_confocal_signal,
)
from minflux_viewer.msr.entry_identity import entry_title
from minflux_viewer.ui.analysis.confocal_mapping_dialog import (
    ConfocalManualAlignmentDialog,
    ConfocalMappingOptionsDialog,
)

from .preview_data import MAX_PLOT_ROWS, MAX_SELECTIONS


def _sample_positions(mfx, check_cancelled=None):
    if "loc" in (mfx.dtype.names or ()):
        values = mfx["loc"]
    else:
        values = mfx["itr"]["loc"]
    if values.ndim == 3:
        values = values[:, -1]
    valid = mfx["vld"] if "vld" in (mfx.dtype.names or ()) else None
    def chunks():
        for start in range(0, len(values), 100000):
            if check_cancelled is not None:
                check_cancelled()
            block = values[start:start + 100000]
            mask = np.isfinite(block).all(axis=1)
            if valid is not None:
                mask &= valid[start:start + len(block)].astype(bool)
            yield block, mask
    count = sum(np.count_nonzero(mask) for _block, mask in chunks())
    stride = max(1, math.ceil(count / MAX_PLOT_ROWS))
    parts, skip = [], 0
    for block, mask in chunks():
        indices = np.flatnonzero(mask)
        parts.append(block[indices[skip::stride]])
        skip = (skip - len(indices)) % stride
    sampled = np.concatenate(parts) if parts else np.empty((0, 3))
    if sampled.shape[1] == 2:
        sampled = np.column_stack([sampled, np.zeros(len(sampled))])
    return sampled


def start_mapping_preview(reader, key, entry):
    path = Path(reader._current_path)
    parsed = reader.parsed
    stacks, rois, labels = (parsed.get(name) for name in ("obf_stacks", "acquisition_rois", "did_label_map"))
    selected = [{"dataset_key": key, "did": entry.get("did", "")}]
    title = entry_title(parsed, key, entry)
    def work(report):
        report("Finding calibrated image channels")
        if stacks is None or rois is None or labels is None:
            return discover_confocal_candidates(path, selected)
        return detect_confocal_candidates(stacks, rois, selected, did_label_map=labels)
    def done(candidates):
        if not candidates:
            QMessageBox.information(reader, "Map confocal signal", "No calibrated scalar image channel matches this "
                                    "dataset's acquisition ROI within 1%. Overview images may still be viewed with View image series…")
            return
        _choose(reader, path, title, entry["_mfx"], candidates)
    reader._start_inspection_task(work, done, "Find image channels for mapping QC")


def _choose(reader, path, title, mfx, candidates):
    dialog = ConfocalMappingOptionsDialog(candidates, reader)
    dialog.setWindowTitle("Map confocal signal — QC preview")
    dialog.options_widget.alignment_combo.setCurrentText("manual")
    dialog.options_widget.alignment_combo.setEnabled(False)
    dialog.options_widget.alignment_combo.setToolTip("QC shows an adjustable image overlay; changes apply to the preview only.")
    note = QLabel("Preview only: sampled valid, finite source positions, without loading a dataset or changing export data. "
                  "Open with alignment / image mapping… applies mapping to complete viewer datasets.")
    note.setWordWrap(True)
    dialog.layout().insertWidget(0, note)
    try:
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        options = dialog.options()
    finally:
        dialog.deleteLater()
    if len(options.choices) > MAX_SELECTIONS:
        raise ValueError(f"Select at most {MAX_SELECTIONS} image channels for QC")
    def work(report):
        positions = _sample_positions(mfx, lambda: report("Preparing valid localization QC sample"))
        if not len(positions):
            raise ValueError("No valid, finite localization positions are available for mapping QC")
        images = []
        for choice in options.choices:
            report(f"Reading image: {choice.candidate.name}")
            images.append(load_confocal_candidate_array(path, choice.candidate))
        return positions, images
    def done(result):
        _show(reader, title, options, *result)
    estimate = sum(math.prod(choice.candidate.shape) * 8 for choice in options.choices)
    reader._start_inspection_task(work, done, "Prepare image/localization QC", estimated_bytes=estimate)


def _show(reader, title, options, positions, images):
    # Group equal geometry so manually moving a shared image frame moves all
    # selected channels together, as in the complete dataset mapping workflow.
    groups = {}
    for choice, image in zip(options.choices, images):
        candidate = choice.candidate
        geometry = (candidate.shape, candidate.x_start_m, candidate.y_start_m,
                    candidate.x_step_m, candidate.y_step_m)
        groups.setdefault(geometry, []).append((choice, image))
    prepared = []
    for group in groups.values():
        first, image = group[0]
        dialog = ConfocalManualAlignmentDialog(first.candidate, image, positions[:, 0], positions[:, 1], reader,
                    dataset_name=title, channels=[(choice.candidate, value) for choice, value in group])
        dialog.setWindowTitle("Confocal signal QC preview — " + title)
        note = QLabel("QC preview only. Inspect image/localization overlap; any adjustment applies only to this preview.")
        note.setWordWrap(True)
        dialog.layout().insertWidget(0, note)
        try:
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
            transform = dialog.transform
        finally:
            dialog.deleteLater()
        prepared.extend((choice, value, transform) for choice, value in group)
    def work(report):
        results = []
        for choice, image, transform in prepared:
            report(f"Sampling signal: {choice.candidate.name}")
            signal = sample_confocal_signal(image, choice.candidate, positions[:, 0], positions[:, 1], positions[:, 2],
                        dimension=options.dimension, method=options.method, transform=transform)
            results.append((choice, signal))
        return results
    def done(results):
        for choice, signal in results:
            finite = signal[np.isfinite(signal)]
            reader._inspection_note(f"{choice.candidate.name}: QC sample {len(finite):,}/{len(signal):,} positions in bounds; "
                                    "no viewer dataset or export field changed.")
            reader._plot_data(finite, f"Signal QC — {title}", choice.attribute_name, "histogram")
    reader._start_inspection_task(work, done, "Sample image signal for QC")
