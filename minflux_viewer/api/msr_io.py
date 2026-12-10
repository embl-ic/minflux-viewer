"""MSR acquisition reading and conversion, usable without a running viewer.

Conversion uses existing-path conflicts, not the hash/receipt resume contract
of mfv.io.batch. Native parsing/writing completes before its next checkpoint.
"""
from __future__ import annotations

from ..msr.conversion import ConversionJob
from ..msr.read import Acquisition

__all__ = ["job", "from_config", "read"]


def job():
    """New independent conversion job; default content is all available components."""
    return ConversionJob()


def from_config(config):
    """Create a job from a versioned, independently copied configuration."""
    return ConversionJob.from_config(config)


def read(path):
    """Parse an acquisition; use as a context manager and choose explicit entries."""
    return Acquisition(path)
