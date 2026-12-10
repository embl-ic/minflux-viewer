"""A Viewer Zarr export reopens with the acquisition context the MSR had.

Viewer Zarr is the self-contained format: reopening it should give the same
acquisition facts as opening the source ``.msr`` directly. Found by the
2026-12-08 export audit on real data (values matched in every format; these
two facts did not):

- ``acquisition_date`` is stored in the Zarr's native ``mfx`` attributes but is
  not put back on the dataset, so recipe identity matching, particle identity
  and a later ``.msr`` save have no acquisition date.
- A modern file records its used beads in the top-level ``mbm`` group, which
  the Zarr export never captures (it keeps ``grd/mbm``), so the reopened
  dataset shows every named bead instead of the recorded selection.
"""
from __future__ import annotations

from pathlib import Path

from minflux_viewer.msr.conversion import ConversionJob
from minflux_viewer.msr.writer import MsrChannel, write_minflux_msr
from tests.test_msr_entry_identity import _beads, _mfx

DATE = "2026-04-21T13:09:33+02:00"


def _modern_acquisition(path: Path) -> Path:
    """Two named beads, only one of them recorded as used (modern ``mbm`` layout)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    write_minflux_msr(path, [MsrChannel(
        mfx=_mfx(60, seed=2), name="run", beads=_beads([12, 15], seed=9),
        points_by_gri={"12": {"gri": 12, "name": "R113"}, "15": {"gri": 15, "name": "R200"}},
        used=["R113"], acquisition_date=DATE)])
    return path


def _direct_and_reopened(tmp_path):
    from minflux_viewer.core.minflux_zarr import load_minflux_zarr_project
    from minflux_viewer.msr.read import Acquisition

    source = _modern_acquisition(tmp_path / "in" / "one.msr")
    with Acquisition(source) as acquisition:
        direct = acquisition.dataset(acquisition.entries[0]["key"])
    report = ConversionJob().add_file(source).include("mfx", "mbm").output(
        data_format="zarr", directory=tmp_path / "out").convert()
    assert report["completed"] == 1
    stored = load_minflux_zarr_project(tmp_path / "out" / "one" / "one.zarr").datasets[0]
    return direct, stored


def test_the_direct_open_carries_the_recorded_facts(tmp_path):
    from minflux_viewer.plugins.msr_reader.beads_drift import dataset_bead_drift

    direct, _stored = _direct_and_reopened(tmp_path)
    assert direct.metadata["acquisition_date"] == DATE
    assert direct.metadata["mbm_used"] == ["R113"]
    assert [bead["rid"] for bead in dataset_bead_drift(direct)] == ["R113"]


def test_a_reopened_viewer_zarr_keeps_the_acquisition_date(tmp_path):
    direct, stored = _direct_and_reopened(tmp_path)
    assert stored.metadata.get("acquisition_date") == direct.metadata["acquisition_date"]


def test_a_reopened_viewer_zarr_keeps_the_recorded_used_beads(tmp_path):
    from minflux_viewer.plugins.msr_reader.beads_drift import dataset_bead_drift

    _direct, stored = _direct_and_reopened(tmp_path)
    assert stored.metadata.get("mbm_used") == ["R113"]
    assert [bead["rid"] for bead in dataset_bead_drift(stored)] == ["R113"]
