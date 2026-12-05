"""Tests for content-based format detection (recovers mislabelled files)."""

import io

import numpy as np
import pytest

from minflux_viewer.core.format_sniff import (
    MAGIC_FORMATS,
    SIGNATURE_KINDS,
    file_text_encoding,
    sniff_format,
)


def test_npy_magic(tmp_path):
    p = tmp_path / "a.npy"
    np.save(p, np.arange(10.0))
    assert sniff_format(p) == "npy"


def test_npy_mislabelled_as_json(tmp_path):
    # The motivating case: a NumPy array saved with a .json name.
    buf = io.BytesIO()
    np.save(buf, np.zeros((5, 3)))
    p = tmp_path / "data.json"
    p.write_bytes(buf.getvalue())
    assert sniff_format(p) == "npy"          # content wins over the extension
    assert "npy" in MAGIC_FORMATS


def test_mat_v73_is_a_matlab_header_over_hdf5(tmp_path):
    """MATLAB v7.3 is HDF5 behind a 128-byte text header, its HDF5 superblock
    at byte 512; the header is what makes it a MAT file."""
    p = tmp_path / "a.mat"
    header = b"MATLAB 7.3 MAT-file, Platform: x, HDF5 schema 1.00 .".ljust(128, b" ")
    p.write_bytes(header + b"\x00" * 384 + b"\x89HDF\r\n\x1a\n" + b"\x00" * 64)
    assert sniff_format(p) == "mat"


@pytest.mark.parametrize("offset", [0, 512, 1024, 2048])
def test_plain_hdf5_at_every_user_block_offset(tmp_path, offset):
    p = tmp_path / "a.h5"
    p.write_bytes(b"\x00" * offset + b"\x89HDF\r\n\x1a\n" + b"\x00" * 64)
    assert sniff_format(p) == "hdf5"


def test_mat_classic_header(tmp_path):
    p = tmp_path / "a.mat"
    p.write_bytes(b"MATLAB 5.0 MAT-file, Platform: ..." + b"\x00" * 64)
    assert sniff_format(p) == "mat"


def test_xlsx_zip_magic(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    wb = openpyxl.Workbook()
    wb.active.append(["x", "y"])
    p = tmp_path / "a.xlsx"
    wb.save(p)
    assert sniff_format(p) == "xlsx"


def test_tiff_magic(tmp_path):
    p = tmp_path / "a.tif"
    p.write_bytes(b"II*\x00" + b"\x00" * 64)
    assert sniff_format(p) == "tiff"
    p2 = tmp_path / "b.tif"
    p2.write_bytes(b"MM\x00*" + b"\x00" * 64)
    assert sniff_format(p2) == "tiff"


@pytest.mark.parametrize("head", [b"II+\x00", b"MM\x00+"])
def test_bigtiff_magic(tmp_path, head):
    p = tmp_path / "big.tif"
    p.write_bytes(head + b"\x08\x00\x00\x00" + b"\x00" * 64)
    assert sniff_format(p) == "tiff"


@pytest.mark.parametrize("kind,head", [
    ("obf", b"OMAS_BF\n\xff\xff"),
    ("roi", b"Iout\x00\xe3\x01\x00"),
    ("png", b"\x89PNG\r\n\x1a\n"),
    ("jpeg", b"\xff\xd8\xff\xe0"),
    ("gif", b"GIF89a"),
    ("webp", b"RIFF\x10\x00\x00\x00WEBP"),
    ("pdf", b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n"),
    ("appledouble", b"\x00\x05\x16\x07\x00\x02\x00\x00"),
])
def test_fixed_signatures(tmp_path, kind, head):
    p = tmp_path / "file.bin"
    p.write_bytes(head + b"\x00" * 64)
    assert sniff_format(p) == kind
    assert kind in SIGNATURE_KINDS


def test_svg_is_told_from_tables_and_other_xml(tmp_path):
    """An SVG's first line may hold commas; XML without an <svg> root is not one."""
    svg = tmp_path / "a.out"
    svg.write_text('<?xml version="1.0" encoding="UTF-8"?>\n<!-- made, by hand -->\n'
                   '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0,0,4,4"/>\n',
                   encoding="utf-8")
    assert sniff_format(svg) == "svg"
    other = tmp_path / "b.out"
    other.write_text('<?xml version="1.0"?>\n<OME><Image/></OME>\n', encoding="utf-8")
    assert sniff_format(other) is None
    note = tmp_path / "c.txt"
    note.write_text("Saved as %PDF-1.4, then printed\n", encoding="utf-8")
    assert sniff_format(note) != "pdf"


def test_bmp_needs_its_own_size_not_just_bm(tmp_path):
    """"BM" alone also starts text; the header's file size makes it specific."""
    body = b"\x00" * 60
    size = 14 + len(body)
    p = tmp_path / "a.bmp"
    p.write_bytes(b"BM" + size.to_bytes(4, "little") + b"\x00" * 4
                  + (54).to_bytes(4, "little") + body)
    assert sniff_format(p) == "bmp"
    text = tmp_path / "bmi.csv"
    text.write_text("BMI,height\n20,180\n", encoding="utf-8")
    assert sniff_format(text) == "delimited"


@pytest.mark.parametrize("members,kind", [
    ({".zgroup": "{}", ".zattrs": "{}", "mfx/.zarray": "{}"}, "zarr_zip"),
    ({"a.npy": b"x", "b.npy": b"y"}, "npz"),
    ({"0001-0001.roi": b"Iout", "0002-0002.roi": b"Iout"}, "roi_zip"),
    ({"readme.txt": "hello"}, "zip"),
])
def test_zip_contents_decide_the_kind(tmp_path, members, kind):
    import zipfile

    p = tmp_path / "archive.zip"
    with zipfile.ZipFile(p, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    assert sniff_format(p) == kind


def test_utf16_text_is_read_as_text(tmp_path):
    """Excel's "Unicode Text" export is UTF-16 with a byte-order mark."""
    table = tmp_path / "t.txt"
    table.write_text("x\ty\ttid\n1\t2\t3\n", encoding="utf-16")
    assert sniff_format(table) == "delimited"
    assert file_text_encoding(table) == "utf-16"
    plain = tmp_path / "u.csv"
    plain.write_text("x,y\n1,2\n", encoding="utf-8")
    assert file_text_encoding(plain) == "utf-8-sig"


def test_json_structure(tmp_path):
    p = tmp_path / "a.json"
    p.write_text('  \n[{"x": 1, "y": 2}]', encoding="utf-8")
    assert sniff_format(p) == "json"


def test_delimited_text(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text("x [nm],y [nm],tid\n10,20,0\n11,21,0\n", encoding="utf-8")
    assert sniff_format(p) == "delimited"


def test_empty_and_unknown(tmp_path):
    empty = tmp_path / "e.dat"
    empty.write_bytes(b"")
    assert sniff_format(empty) is None
    binary = tmp_path / "b.dat"
    binary.write_bytes(bytes(range(256)) * 4)        # control-byte heavy, no magic
    assert sniff_format(binary) is None
    missing = tmp_path / "nope.dat"
    assert sniff_format(missing) is None
