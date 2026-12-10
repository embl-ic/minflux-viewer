"""What an MSR conversion job reports, where each source's output goes, and stops.

The conversion contract is deliberately weaker than ``mfv.io.batch`` (no
receipts, path-based skip). That makes two things carry the weight instead:
the report must name what was written, and a source must always map to the
same output folder -- otherwise "skip" can take one source's files for
another's.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from minflux_viewer.msr.conversion import ConversionJob
from minflux_viewer.msr.writer import MsrChannel, write_minflux_msr
from tests.test_msr_entry_identity import _beads, _mfx


def write_acquisition(path: Path, *names: str) -> Path:
    """A vendor-style ``.msr`` (no viewer state) with one dataset per name."""
    path.parent.mkdir(parents=True, exist_ok=True)
    channels = [
        MsrChannel(mfx=_mfx(60, seed=index + 1), name=name, beads=_beads([12, 15], seed=9),
                   points_by_gri={"12": {"gri": 12, "name": "R113"},
                                  "15": {"gri": 15, "name": "R200"}},
                   used=["R113", "R200"])
        for index, name in enumerate(names)]
    write_minflux_msr(path, channels)
    return path


def _empty_msr(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")                  # plan() discovers; it does not parse
    return path


def test_plan_keeps_explicit_files_and_refuses_nothing_it_cannot_see(tmp_path):
    a = _empty_msr(tmp_path / "A" / "x.msr")
    b = _empty_msr(tmp_path / "B" / "y.msr")
    plan = ConversionJob().add_file(a).add_file(b).add_file(a).output(
        directory=tmp_path / "out").plan()
    assert [item["source"] for item in plan["files"]] == [str(a), str(b)]
    assert len({item["directory"] for item in plan["files"]}) == 2


def test_the_report_lists_every_file_the_conversion_wrote(tmp_path):
    source = write_acquisition(tmp_path / "in" / "one.msr", "run")
    out = tmp_path / "out"
    report = ConversionJob().add_file(source).output(data_format="npy", directory=out).convert()
    assert report["completed"] == 1
    reported = {Path(o["path"]).resolve() for o in report["files"][0]["outputs"]}
    written = {path.resolve() for path in out.rglob("*") if path.is_file()}
    assert any(path.name.endswith("_mfx.npy") for path in written)
    assert written - reported == set()


def test_a_source_keeps_its_output_folder_whatever_else_is_converted(tmp_path):
    a = _empty_msr(tmp_path / "A" / "x.msr")
    b = _empty_msr(tmp_path / "B" / "x.msr")
    out = tmp_path / "out"
    try:
        both = ConversionJob().add_file(a).add_file(b).output(directory=out).plan()
    except ValueError:
        return                 # refusing colliding names, as before, is also safe
    target = {item["source"]: item["directory"] for item in both["files"]}[str(b)]
    alone = ConversionJob().add_file(b).output(directory=out).plan()
    assert alone["files"][0]["directory"] == target


class _Stop(Exception):
    """Stands in for the task machinery's cancellation exception."""


def test_a_stopped_conversion_still_reports_the_sources_it_finished(tmp_path):
    first = write_acquisition(tmp_path / "in" / "first.msr", "run")
    second = write_acquisition(tmp_path / "in" / "second.msr", "run")
    stop = {"requested": False}

    def progress(_done, _total, label):
        if label == "Reading second.msr":
            stop["requested"] = True

    def check_cancelled():
        if stop["requested"]:
            raise _Stop()

    job = ConversionJob().add_file(first).add_file(second).output(
        data_format="npy", directory=tmp_path / "out")
    try:
        report = job.convert(progress=progress, check_cancelled=check_cancelled)
    except _Stop as exc:
        report = getattr(exc, "report", None)
    assert report is not None
    assert [item["status"] for item in report["files"]] == ["completed", "stopped"]


@pytest.mark.parametrize("data_format", ["npy", "zarr"])
def test_manifest_and_result_link_the_same_primary_outputs(tmp_path, data_format):
    source = write_acquisition(tmp_path / "in" / "one.msr", "run")
    report = ConversionJob().add_file(source).output(data_format=data_format, directory=tmp_path / "out").convert()
    result = report["files"][0]
    manifest = json.loads((Path(result["directory"]) / "manifest.json").read_text())
    assert manifest["content"]["outputs"] == result["outputs"]
    primary = [Path(item["path"]) for item in result["outputs"]
               if Path(item["path"]).suffix == "." + data_format]
    assert primary and all(path.exists() for path in primary)


def test_partial_stop_retains_outputs_and_marks_unstarted_sources(tmp_path):
    sources = [write_acquisition(tmp_path / "in" / f"{name}.msr", "run") for name in ("one", "two")]
    job = ConversionJob().add_file(sources[0]).add_file(sources[1]).output(
        data_format="npy", directory=tmp_path / "out")
    stop = []

    def progress(_done, _total, label):
        if "· npy" in label:
            stop.append(True)

    def checkpoint():
        if stop:
            raise _Stop("requested")

    with pytest.raises(_Stop) as caught:
        job.convert(progress=progress, check_cancelled=checkpoint)
    report = caught.value.report
    assert report == job.report
    assert [item["status"] for item in report["files"]] == ["stopped", "pending"]
    assert report["stopped"] == 1 and report["pending"] == 1
    outputs = report["files"][0]["outputs"]
    assert any(item["path"].endswith("_mfx.npy") for item in outputs)
    assert all(Path(item["path"]).is_file() for item in outputs)
    report["files"].clear()
    assert len(job.report["files"]) == 2


def test_output_expands_environment_and_user_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("MFV_CONVERSION_OUTPUT", str(tmp_path / "out"))
    token = "%MFV_CONVERSION_OUTPUT%" if os.name == "nt" else "$MFV_CONVERSION_OUTPUT"
    job = ConversionJob().output(directory=token)
    assert Path(job.to_config()["directory"]) == tmp_path / "out"
    assert Path(ConversionJob().output(directory="~/msr-export").to_config()["directory"]) == Path.home() / "msr-export"


def test_read_retains_warnings_and_refuses_missing_declared_entries(tmp_path, monkeypatch):
    from minflux_viewer.msr import msr_parser
    from minflux_viewer.msr.read import Acquisition

    parsed = {"datasets": [], "obf_stacks": []}

    def parse(*_args, log):
        log("[warn] optional legacy metadata unavailable")
        return parsed

    monkeypatch.setattr(msr_parser, "parse_general", parse)
    with Acquisition(tmp_path / "input.msr") as source:
        assert source.diagnostics == ["[warn] optional legacy metadata unavailable"]
    parsed["obf_stacks"].append({"raw_index": 8, "minflux_type": "data"})
    with pytest.raises(ValueError, match="8.*could not be decoded"):
        Acquisition(tmp_path / "input.msr")
