"""Explicit admission choices when a Reader working copy changes processing."""
from __future__ import annotations

import json

from PyQt6.QtWidgets import QMessageBox


def processing_record(dataset):
    metadata = dataset.metadata
    keys = ("msr_drift_correction", "msr_source_size", "msr_source_mtime_ns", "confocal_signal_mappings")
    value = {key: metadata.get(key) for key in keys}
    value["overlay_transform"] = dataset.state.get("overlay_transform")
    value["mapped_attributes"] = sorted(name for name in dataset.attr.keys() if "confocal" in name.lower())
    return value


def processing_signature(dataset):
    return _json(processing_record(dataset))


def _json(value):
    return json.dumps(value, sort_keys=True, default=lambda item: item.tolist())


def processing_changes(new, old):
    current, previous = processing_record(new), processing_record(old)
    labels = {"msr_drift_correction": "drift correction", "msr_source_size": "source revision",
              "msr_source_mtime_ns": "source revision", "confocal_signal_mappings": "confocal mapping",
              "overlay_transform": "channel registration", "mapped_attributes": "mapped attributes"}
    changes = []
    for key, label in labels.items():
        if _json(current[key]) == _json(previous[key]):
            continue
        if key == "msr_drift_correction":
            old_recipe, new_recipe = previous[key], current[key]
            before = f"beads {old_recipe.get('gris', [])}" if old_recipe else "recorded correction"
            after = f"beads {new_recipe.get('gris', [])}" if new_recipe else "recorded correction"
            label += f" ({before} → {after}; settings changed)"
        if label not in changes:
            changes.append(label)
    return "; ".join(changes)


def resolve_reader_reopens(state, owner, parent, datasets):
    """Resolve the complete set before admission; cancellation changes no registry."""
    by_path = {dataset.file.path: dataset for dataset in state.datasets}
    matched = [(dataset, by_path[dataset.file.path]) for dataset in datasets if dataset.file.path in by_path]
    changed = [(new, old) for new, old in matched if processing_signature(new) != processing_signature(old)]
    if not changed:
        return True
    box = QMessageBox(parent)
    box.setWindowTitle("Reader data differ from loaded datasets")
    box.setIcon(QMessageBox.Icon.Question)
    descriptions = [f"{new.name}: {processing_changes(new, old)}" for new, old in changed]
    titles = "\n".join(descriptions[:6])
    if len(changed) > 6:
        titles += f"\n… and {len(changed) - 6} more changed datasets"
    box.setText("Changed in the Reader (loaded → Reader):\n\n" + titles)
    box.setDetailedText("Changed datasets:\n" + "\n".join(descriptions) +
                        "\n\nAll matching selected datasets affected by this choice:\n" +
                        "\n".join(new.name for new, _old in matched))
    box.setInformativeText(
        f"This choice applies to all {len(matched)} matching selected dataset(s), including unchanged matches. "
        "Update existing closes and reloads them. Their windows, filters, "
        "derived results and affected overlay grouping are reset using normal load preferences. "
        "Open separate copy keeps existing data and opens independently named Reader copies. "
        "Cancel leaves the loaded datasets unchanged.")
    update = box.addButton("Update existing", QMessageBox.ButtonRole.AcceptRole)
    separate = box.addButton("Open separate copy", QMessageBox.ButtonRole.ActionRole)
    cancel = box.addButton(QMessageBox.StandardButton.Cancel)
    box.setDefaultButton(cancel)
    box.exec()
    choice = box.clickedButton()
    if choice is not update and choice is not separate:
        return False
    if any(state.index_of_dataset(old) is None for _new, old in matched):
        raise ValueError("Loaded datasets changed while choosing the target; open again.")
    if choice is separate:
        taken = {dataset.file.path for dataset in state.datasets}
        for dataset, original in matched:
            name, number = dataset.file.name, 1
            while dataset.file.path in taken:
                dataset.file.name = f"{name} (Reader copy {number})"
                number += 1
            taken.add(dataset.file.path)
            dataset.metadata["reader_copy_of"] = original.file.path
    else:
        indices = [state.index_of_dataset(old) for _new, old in matched]
        if owner is not None and hasattr(owner, "close_datasets"):
            owner.close_datasets(indices)
        else:
            for index in sorted(indices, reverse=True):
                state.remove_dataset(index)
    return True
