"""Recognition of versioned MSR conversion metadata, never localization data."""
from __future__ import annotations

MARKER = "minflux_viewer_msr_export"
SCHEMA = 1


def is_msr_export_metadata(path):
    from .json_probe import as_probe

    probe = as_probe(path)
    return probe.top == "object" and probe.has_key(MARKER) is True


def payload(kind, content, **source):
    return {MARKER: {"schema": SCHEMA, "kind": kind}, **source, "content": content}
