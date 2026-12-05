"""
minflux_viewer.core.format_sniff
=================================
Identify a file's real kind from its **content** (signature bytes / structure),
independent of its name. :mod:`minflux_viewer.core.open_resolution` uses it as
the second opinion: the extension is trusted first, and the content decides only
when the extension contradicts a signature, is missing or unknown, or opening by
it failed.

``sniff_format(path)`` returns one kind:

* binary, identified by a fixed signature (:data:`SIGNATURE_KINDS`) --
  ``npy`` ``npz`` ``mat`` ``hdf5`` ``xlsx`` ``zarr_zip`` ``roi_zip`` ``zip``
  ``tiff`` ``obf`` ``roi`` ``png`` ``jpeg`` ``gif`` ``bmp`` ``webp`` ``pdf``
  ``appledouble``;
* text, identified by structure (:data:`TEXT_KINDS`) -- ``svg``, ``json``,
  ``delimited``;
* ``None`` -- not identified.

A signature is a byte string at a fixed offset, written by the format itself, so
it reads the same on every operating system. Byte order is recorded inside the
files that have one (TIFF ``II``/``MM``, the MAT endian flag, a ``.npy`` dtype).

Text has no signature. UTF-8 (with or without a byte-order mark) and UTF-16
with a byte-order mark are decoded; :func:`text_encoding` tells readers which.

Qt-free and pure.
"""

from __future__ import annotations

import os
from pathlib import Path

__all__ = [
    "SIGNATURE_KINDS", "TEXT_KINDS", "KIND_LABELS", "MAGIC_FORMATS", "HEAD_BYTES",
    "sniff_format", "text_encoding", "file_text_encoding", "zip_kind",
]

#: Kinds identified by a binary signature.
SIGNATURE_KINDS = frozenset({
    "npy", "npz", "mat", "hdf5", "xlsx", "zarr_zip", "roi_zip", "zip", "tiff",
    "obf", "roi", "png", "jpeg", "gif", "bmp", "webp", "pdf", "appledouble",
})
#: Kinds identified by text structure only (advisory, never a contradiction).
TEXT_KINDS = frozenset({"svg", "json", "delimited"})
#: Former name of :data:`SIGNATURE_KINDS`, kept for callers that imported it.
MAGIC_FORMATS = SIGNATURE_KINDS

#: What each kind is, in words, for the Log and error messages.
KIND_LABELS: dict[str, str] = {
    "npy": "a NumPy array (.npy)",
    "npz": "a NumPy archive (.npz)",
    "mat": "a MATLAB file (.mat)",
    "hdf5": "an HDF5 file (.h5 / .ims)",
    "xlsx": "an Excel workbook (.xlsx)",
    "zarr_zip": "a sealed Zarr store (.zarr.zip)",
    "roi_zip": "an ImageJ ROI set (.zip)",
    "zip": "a zip archive whose contents are not a known format",
    "tiff": "a TIFF image",
    "obf": "an Imspector OBF file (.msr / .obf)",
    "roi": "an ImageJ ROI (.roi)",
    "png": "a PNG image",
    "jpeg": "a JPEG image",
    "gif": "a GIF image",
    "bmp": "a BMP image",
    "webp": "a WebP image",
    "pdf": "a PDF document",
    "appledouble": ("a macOS metadata file (the '._' companion macOS writes on "
                    "non-Mac drives), not data"),
    "svg": "an SVG drawing",
    "json": "JSON text",
    "delimited": "a delimited text table",
}

#: Bytes read to decide. HDF5 may start after a user block of 512, 1024 or 2048
#: bytes (MATLAB v7.3 uses 512), so the head reaches past offset 2048.
HEAD_BYTES = 4096

_HDF5 = b"\x89HDF\r\n\x1a\n"
_HDF5_OFFSETS = (0, 512, 1024, 2048)
_OBF = b"OMAS_BF\n\xff\xff"
_PNG = b"\x89PNG\r\n\x1a\n"
_PDF = b"%PDF-"          # at offset 0: text that merely mentions it is not a PDF
_APPLEDOUBLE = b"\x00\x05\x16\x07"
_TIFF = (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")   # classic, BigTIFF
_ZIP = (b"PK\x03\x04", b"PK\x05\x06")                       # member, empty archive
_UTF16_BOMS = (b"\xff\xfe", b"\xfe\xff")


def text_encoding(head: bytes) -> str:
    """The codec to read text starting with *head*: ``utf-16`` when it opens
    with a UTF-16 byte-order mark, else ``utf-8-sig`` (which also reads plain
    UTF-8 and drops a UTF-8 byte-order mark)."""
    return "utf-16" if head[:2] in _UTF16_BOMS else "utf-8-sig"


def file_text_encoding(path) -> str:
    """:func:`text_encoding` of a file's first bytes (``utf-8-sig`` if unreadable)."""
    try:
        with open(path, "rb") as handle:
            return text_encoding(handle.read(2))
    except OSError:
        return "utf-8-sig"


def zip_kind(path) -> str:
    """What a zip archive holds, from its member names only (the central
    directory; nothing is decompressed)."""
    import zipfile

    try:
        with zipfile.ZipFile(path) as archive:
            names = [name for name in archive.namelist() if not name.endswith("/")]
    except (OSError, ValueError, zipfile.BadZipFile):
        return "zip"
    lowered = [name.lower() for name in names]
    if ".zgroup" in lowered or ".zattrs" in lowered:
        return "zarr_zip"
    if "[content_types].xml" in lowered:
        return "xlsx"
    if lowered and all(name.endswith(".npy") for name in lowered):
        return "npz"
    if lowered and all(name.endswith(".roi") for name in lowered):
        return "roi_zip"
    return "zip"


def _is_bmp(head: bytes, size: int) -> bool:
    # "BM" alone also starts ordinary text; the header's own file size and its
    # zero reserved field make the signature specific.
    return (head[:2] == b"BM" and len(head) >= 14
            and int.from_bytes(head[2:6], "little") == size
            and head[6:10] == b"\x00\x00\x00\x00")


def _looks_text(head: bytes) -> str | None:
    """Decode a header as text if it is plausibly text (few control bytes)."""
    if head[:2] in _UTF16_BOMS:
        try:
            return head.decode("utf-16", errors="ignore")
        except UnicodeDecodeError:
            return None
    if b"\x00" in head:
        return None
    ctrl = sum(1 for b in head if b < 9 or (13 < b < 32))
    if ctrl > 0.05 * max(1, len(head)):
        return None
    try:
        return head.decode("utf-8-sig", errors="strict")
    except UnicodeDecodeError:
        return head.decode("utf-8", errors="ignore")


def sniff_format(path: str | Path) -> str | None:
    """The kind of *path* from its leading bytes. See the module docstring."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(HEAD_BYTES)
            size = os.fstat(fh.fileno()).st_size
    except OSError:
        return None
    if not head:
        return None

    # --- binary signatures ---
    if head[:6] == b"\x93NUMPY":
        return "npy"
    if head[:6] == b"MATLAB":
        return "mat"                       # v5-v7 header; v7.3 = this + HDF5 at 512
    if any(head[offset:offset + 8] == _HDF5 for offset in _HDF5_OFFSETS):
        return "hdf5"
    if head[:4] in _ZIP:
        return zip_kind(path)
    if head[:4] in _TIFF:
        return "tiff"
    if head[:10] == _OBF:
        return "obf"
    if head[:4] == b"Iout":
        return "roi"
    if head[:8] == _PNG:
        return "png"
    if head[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if head[:6] in (b"GIF87a", b"GIF89a"):
        return "gif"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "webp"
    if _is_bmp(head, size):
        return "bmp"
    if head[:5] == _PDF:
        return "pdf"
    if head[:4] == _APPLEDOUBLE:
        return "appledouble"

    # --- text structure ---
    text = _looks_text(head)
    if text is None:
        return None
    stripped = text.lstrip("﻿ \t\r\n")
    # Before the table check: an SVG's first line can hold commas.
    if stripped[:1] == "<" and "<svg" in stripped:
        return "svg"
    if stripped[:1] in ("{", "["):
        return "json"
    lines = stripped.splitlines()
    first_line = lines[0] if lines else ""
    if first_line and any(d in first_line for d in (",", "\t", ";")):
        return "delimited"
    return None
