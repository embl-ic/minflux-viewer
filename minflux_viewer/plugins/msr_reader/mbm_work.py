"""Detached numerical work shared by the combined Reader bead tools."""
from __future__ import annotations

import copy

import numpy as np

from minflux_viewer.core.bead_alignment import align_channels_from_arrays
from minflux_viewer.msr import acquisition
from minflux_viewer.msr.entry_identity import entry_title, recorded_mbm_metadata
from minflux_viewer.msr.mbm_drift import (
    DriftCorrectionError,
    drift_curve,
    per_bead_curves,
    prepare_correction,
    usable_bead_gris,
)
from minflux_viewer.msr.session import state_namespace_for
from minflux_viewer.msr.session_alignment import AlignmentSession

from .beads_drift import extract_bead_drift


def prepare_mbm(parsed, entries, report):
    result = []
    for key, entry in entries:
        report("Reading bead traces and localization bounds")
        meta = recorded_mbm_metadata(entry, entry.get("_mbm_meta")) or {}
        beads = extract_bead_drift(entry.get("_mbm"), meta.get("points_by_gri"), None)
        recorded = ([] if "used" in meta and not meta["used"] else
                    extract_bead_drift(entry.get("_mbm"), meta.get("points_by_gri"), meta.get("used")))
        mfx = entry.get("_mfx")
        bounds = acquisition.localization_bounds(mfx, lambda: report("Reading localization bounds")) if mfx is not None else None
        result.append(dict(key=key, name=entry_title(parsed, key, entry), beads=beads,
                           recorded={int(bead["gri"]) for bead in recorded}, bounds=bounds,
                           rois=[roi for roi in parsed.get("acquisition_rois", []) if roi.did == entry.get("did")]))
    return result


def prepare_drift(entries, gris, report):
    results = []
    for key, entry in entries:
        report("Computing drift correction from selected beads")
        mfx, points = entry.get("_mfx"), entry.get("_mbm")
        item = dict(key=key, name=entry.get("display_name") or key, mfx=mfx, points=points)
        try:
            usable = usable_bead_gris(points, gris)
            if not usable:
                raise DriftCorrectionError("None of the selected beads has a usable trace.")
            coordinates, stats = prepare_correction(mfx, points, usable)
            report("Preparing drift preview")
            times, drift = drift_curve(points, usable)
            curves = per_bead_curves(points, usable, times)
            step = max(1, len(times) // 3000)
            ptp = np.ptp(drift, axis=0)
            item["preview"] = dict(times=times[::step], drift=drift[::step],
                                   curves={g: value[::step] for g, value in curves.items()},
                                   coordinates=coordinates, stats=stats,
                                   previous=np.array(mfx["loc"], copy=True),
                                   recipe=copy.deepcopy(entry.get("drift_correction")))
            item["preview_summary"] = (
                f"Correction amplitude: X {ptp[0]:.1f}, Y {ptp[1]:.1f}, Z {ptp[2]:.1f} nm; "
                f"{len(usable)} selected usable beads; {stats['n_rows']:,} localizations; "
                f"median shift {stats['median_shift_nm']:.2f} nm; maximum {stats['max_shift_nm']:.2f} nm.")
        except (DriftCorrectionError, ValueError, TypeError) as error:
            item["preview_error"] = str(error)
        results.append(item)
    return results


def prepare_alignment(parsed, keys, reference, selected, transform_type, report):
    session = AlignmentSession(parsed, state_namespace_for(parsed), log=lambda _line: None,
                               transform_type=transform_type)
    titles = dict((key, entry_title(parsed, key, entry)) for key, entry in entries_for(parsed, keys))
    reference_points = session._aligned_mbm_points(reference)
    if reference_points is None:
        raise ValueError("The reference dataset has no bead measurements.")
    reference_points = reference_points[np.isin(reference_points["gri"], list(selected))]
    results = []
    for key in keys:
        if key == reference:
            continue
        report("Fitting selected matched beads")
        points = session._aligned_mbm_points(key)
        if points is None:
            raise ValueError(f"No bead measurements for {titles[key]}.")
        points = points[np.isin(points["gri"], list(selected))]
        results.append(align_channels_from_arrays(titles[reference], reference_points, titles[key], points,
                                                  transform_type=transform_type))
    return results


def entries_for(parsed, keys):
    from minflux_viewer.msr.entry_identity import dataset_items
    return [(key, entry) for key, entry in dataset_items(parsed) if key in keys]
